"""Volatility-ordered 4-block prefix-stable & stage-compacted context serializer.

Implements volatility-ordered physical-compute parsimony and deterministic
stage compaction for embodied long-horizon context management:

  Block 1 (Episode-Static Prefix):
    Frozen system prompt (+ optional static session context / initial scene RGB frame).
    Strictly bit-identical across all turns t = 1..T and across stage rollovers.

  Block 2 (Stage Snapshot v_m):
    Deterministic, bounded state fold of earlier observations (executed actions, measured
    outcomes, confirmed 3D landmarks from visual queries, recent rejections/errors, and
    boundary robot state). Empty in `prefix_stable` (K=inf) and in Stage 0; refreshed only
    every K physical observations in `stage_compact` (default K=6) with zero extra LLM calls.

  Block 3 (Within-Stage Append-Only History):
    Strictly append-only turns within the current stage — zero in-place mutation and zero
    front-evicting sliding-window image deletion.

  Block 4 (Dynamic Turn Tail):
    Current turn feedback/observation, optional ephemeral rescue hint, and current
    observation_id anchor placed strictly at the tail (after images), never mutating Block 1.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from eta0.rollout_context import observation_ids, observation_reminder

CONTEXT_LAYOUTS = frozenset({"legacy", "prefix_stable", "stage_compact"})
STAGE_SNAPSHOT_SCHEMA = "four-block-stage-snapshot-v1"

_SNAPSHOT_NOTICE = (
    "Deterministic state snapshot of earlier observations in this episode. "
    "Live observations and images below take precedence over historical records."
)
_XML_OBS_RE = re.compile(r"<observation>.*?</observation>", re.DOTALL)
_XML_ACTION_RE = re.compile(r"<action>.*?</action>", re.DOTALL)
_XML_FEEDBACK_RE = re.compile(r"<feedback>.*?</feedback>", re.DOTALL)


def canonical_messages_sha256(messages: list[dict[str, Any]]) -> str:
    """Return a deterministic SHA-256 hex digest of a message sequence."""
    payload = json.dumps(
        messages,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _text_parts(message: dict[str, Any]) -> list[str]:
    content = message.get("content")
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        return [
            part["text"]
            for part in content
            if isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
        ]
    return []


def _has_image_part(message: dict[str, Any]) -> bool:
    content = message.get("content")
    if not isinstance(content, list):
        return False
    return any(isinstance(part, dict) and part.get("type") == "image_url" for part in content)


def _first_image_part(message: dict[str, Any]) -> dict[str, Any] | None:
    content = message.get("content")
    if not isinstance(content, list):
        return None
    for part in content:
        if isinstance(part, dict) and part.get("type") == "image_url":
            return copy.deepcopy(part)
    return None


def _round_vec(values: Any, digits: int = 1) -> list[float] | None:
    if not isinstance(values, (list, tuple)) or not values:
        return None
    out: list[float] = []
    for item in values:
        try:
            num = round(float(item), digits)
        except (TypeError, ValueError):
            return None
        out.append(0.0 if num == 0 else num)
    return out


def _try_parse_json(raw: str) -> Any:
    raw = raw.strip()
    if not raw or raw[0] not in "{[":
        return None
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return None


def _xml_elem_to_value(elem: ET.Element) -> Any:
    if elem.attrib.get("null") == "true":
        return None
    if elem.attrib.get("type") == "list":
        return [_xml_elem_to_value(child) for child in list(elem)]
    children = list(elem)
    if children:
        out: dict[str, Any] = {}
        for child in children:
            key = child.attrib.get("key", child.tag) if child.tag == "entry" else child.tag
            val = _xml_elem_to_value(child)
            if key in out:
                if not isinstance(out[key], list):
                    out[key] = [out[key]]
                out[key].append(val)
            else:
                out[key] = val
        return out
    text_val = (elem.text or "").strip()
    if text_val == "true":
        return True
    if text_val == "false":
        return False
    try:
        if text_val and "." not in text_val and "e" not in text_val.lower():
            return int(text_val)
        return float(text_val)
    except ValueError:
        return text_val


def _parse_xml_fragment(raw: str, pattern: re.Pattern[str]) -> dict[str, Any] | None:
    match = pattern.search(raw)
    if not match:
        return None
    try:
        root = ET.fromstring(match.group(0))
    except ET.ParseError:
        return None
    parsed = _xml_elem_to_value(root)
    return parsed if isinstance(parsed, dict) else None


def _parse_numeric_vector_text(raw: Any) -> list[float] | None:
    if isinstance(raw, list):
        return _round_vec(raw)
    if isinstance(raw, str):
        parts = raw.replace(",", " ").split()
        if parts:
            return _round_vec(parts)
    return None


def _is_execution_receipt(message: dict[str, Any]) -> bool:
    """Return True if a user message is purely an execution feedback receipt."""
    if message.get("role") != "user" or _has_image_part(message):
        return False
    texts = _text_parts(message)
    if not texts:
        return False
    first = texts[0].strip()
    parsed = _try_parse_json(first)
    if isinstance(parsed, dict) and "execution" in parsed and "observation_id" not in parsed:
        return True
    if first.startswith("<feedback>") and "<execution>" in first and "<observation>" not in first:
        return True
    return False


def _extract_observation_state(message: dict[str, Any]) -> dict[str, Any]:
    """Extract compact robot pose/gripper state from a JSON or XML observation message."""
    obs_ids = observation_ids([message])
    state: dict[str, Any] = {}
    if obs_ids:
        state["observation_id"] = obs_ids[0]
    for raw in _text_parts(message):
        parsed = _try_parse_json(raw)
        if isinstance(parsed, dict) and "observation_id" in parsed:
            raw_ms = parsed.get("measured_state")
            ms = raw_ms if isinstance(raw_ms, dict) else {}
            eef = ms.get("eef_pose_base") if isinstance(ms.get("eef_pose_base"), dict) else {}
            pos = _round_vec(eef.get("position_mm") or parsed.get("eef_position_mm"))
            if pos is not None:
                state["eef_position_mm"] = pos
            for gkey in ("gripper_open_width_mm", "gripper_width_mm"):
                if ms.get(gkey) is not None:
                    state["gripper_open_width_mm"] = round(float(ms[gkey]), 1)
                    break
            else:
                if ms.get("gripper_openness") is not None:
                    state["gripper_openness"] = round(float(ms["gripper_openness"]), 3)
            return state
        xml_obs = _parse_xml_fragment(raw, _XML_OBS_RE)
        if isinstance(xml_obs, dict):
            eef = xml_obs.get("eef_pose_base")
            if isinstance(eef, dict):
                pos = _parse_numeric_vector_text(eef.get("position_mm"))
                if pos is not None:
                    state["eef_position_mm"] = pos
            for gkey in ("gripper_open_width_mm", "gripper_width_mm"):
                if xml_obs.get(gkey) is not None:
                    try:
                        state["gripper_open_width_mm"] = round(float(xml_obs[gkey]), 1)
                        break
                    except (TypeError, ValueError):
                        pass
            else:
                if xml_obs.get("gripper_openness") is not None:
                    try:
                        state["gripper_openness"] = round(float(xml_obs["gripper_openness"]), 3)
                    except (TypeError, ValueError):
                        pass
            return state
    return state


def _strip_code_fence(raw: str) -> str:
    stripped = raw.strip()
    if stripped.startswith("```") and stripped.endswith("```") and "\n" in stripped:
        return stripped.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return stripped


def _extract_assistant_action(message: dict[str, Any]) -> dict[str, Any] | None:
    """Extract a compact action/query summary from an assistant JSON or XML reply."""
    if message.get("role") != "assistant":
        return None
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        return None
    parsed = _try_parse_json(_strip_code_fence(content))
    if isinstance(parsed, dict) and isinstance(parsed.get("stage"), str):
        rec: dict[str, Any] = {"stage": parsed["stage"]}
        if parsed.get("delta_position_mm") is not None:
            rec["delta_mm"] = _round_vec(parsed["delta_position_mm"])
        if parsed.get("gripper_command") is not None:
            rec["gripper"] = str(parsed["gripper_command"])
        if isinstance(parsed.get("knots"), list) and parsed["knots"]:
            rec["knots"] = len(parsed["knots"])
            last_knot = parsed["knots"][-1]
            if isinstance(last_knot, dict) and last_knot.get("position_base_mm") is not None:
                rec["end_mm"] = _round_vec(last_knot["position_base_mm"])
        if parsed.get("camera") is not None:
            rec["camera"] = str(parsed["camera"])
        return rec
    xml_act = _parse_xml_fragment(content, _XML_ACTION_RE)
    if isinstance(xml_act, dict) and isinstance(xml_act.get("stage"), str):
        rec = {"stage": xml_act["stage"]}
        if xml_act.get("delta_position_mm") is not None:
            rec["delta_mm"] = _parse_numeric_vector_text(xml_act["delta_position_mm"])
        if xml_act.get("gripper_command") is not None:
            rec["gripper"] = str(xml_act["gripper_command"])
        knots = xml_act.get("knots")
        if isinstance(knots, dict) and "knot" in knots:
            knot_list = knots["knot"] if isinstance(knots["knot"], list) else [knots["knot"]]
            rec["knots"] = len(knot_list)
            last_k = knot_list[-1]
            if isinstance(last_k, dict) and last_k.get("position_base_mm") is not None:
                rec["end_mm"] = _parse_numeric_vector_text(last_k["position_base_mm"])
        if xml_act.get("camera") is not None:
            rec["camera"] = str(xml_act["camera"])
        return rec
    return None


def _extract_execution_outcome(message: dict[str, Any]) -> dict[str, Any] | None:
    """Extract compact measured execution outcome from JSON or XML execution feedback."""
    if not _is_execution_receipt(message):
        return None
    for raw in _text_parts(message):
        parsed = _try_parse_json(raw)
        if isinstance(parsed, dict) and isinstance(parsed.get("execution"), dict):
            fb = parsed["execution"]
        else:
            xml_fb = _parse_xml_fragment(raw, _XML_FEEDBACK_RE)
            if not isinstance(xml_fb, dict):
                continue
            fb = xml_fb.get("execution") if isinstance(xml_fb.get("execution"), dict) else xml_fb
        out: dict[str, Any] = {}
        for key in (
            "executed_ticks",
            "interrupted",
            "error",
            "grasp_verified",
            "stop_reason",
            "gripper_open_width_mm",
        ):
            if fb.get(key) is not None and fb.get(key) is not False:
                out[key] = fb[key]
        for dkey in ("achieved_delta_mm", "delta_position_mm"):
            if fb.get(dkey) is not None:
                vec = _parse_numeric_vector_text(fb[dkey])
                if vec is not None:
                    out["measured_delta_mm"] = vec
                break
        return out
    return {}


def _extract_visual_query_landmark(message: dict[str, Any], obs_id: str) -> dict[str, Any] | None:
    """Extract 3D landmark coordinates from visual query (mark_point / bbox) feedback."""
    if message.get("role") != "user" or not _has_image_part(message):
        return None
    for raw in _text_parts(message):
        payload = _try_parse_json(raw)
        if not isinstance(payload, dict):
            payload = _parse_xml_fragment(raw, _XML_FEEDBACK_RE)
        if not isinstance(payload, dict) or payload.get("stage") not in {"mark_point", "bbox"}:
            continue
        rec: dict[str, Any] = {"obs": obs_id, "stage": payload["stage"]}
        if payload.get("camera"):
            rec["cam"] = str(payload["camera"])
        if payload.get("geometry_valid") is False:
            rec["valid"] = False
            if payload.get("invalid_reason"):
                rec["reason"] = str(payload["invalid_reason"])
            return rec
        if payload.get("surface_point_reference_mm") is not None:
            vec = _parse_numeric_vector_text(payload["surface_point_reference_mm"])
            if vec is not None:
                rec["surface_mm"] = vec
        elif isinstance(payload.get("axis_percentiles_mm"), dict):
            axes = payload["axis_percentiles_mm"]
            p50 = []
            for axis in ("x", "y", "z"):
                ad = axes.get(axis)
                if isinstance(ad, dict) and ad.get("p50") is not None:
                    try:
                        p50.append(round(float(ad["p50"]), 1))
                    except (TypeError, ValueError):
                        p50 = []
                        break
            if len(p50) == 3:
                rec["bbox_p50_mm"] = p50
        for fallback_key in ("point_base_mm", "point_robot_base_mm", "center_base_mm", "xyz_mm"):
            if (
                "surface_mm" not in rec
                and "bbox_p50_mm" not in rec
                and payload.get(fallback_key) is not None
            ):
                vec = _parse_numeric_vector_text(payload[fallback_key])
                if vec is not None:
                    rec[fallback_key] = vec
        for depth_key in ("optical_depth_mm", "depth_mm"):
            if payload.get(depth_key) is not None:
                try:
                    rec["depth_mm"] = round(float(payload[depth_key]), 1)
                    break
                except (TypeError, ValueError):
                    pass
        if payload.get("point_xy_px") is not None:
            rec["px"] = payload["point_xy_px"]
        elif payload.get("bbox_xyxy_px") is not None:
            rec["bbox_px"] = payload["bbox_xyxy_px"]
        return rec
    return None


def _extract_rejection_error(message: dict[str, Any]) -> str | None:
    if message.get("role") != "user" or _has_image_part(message):
        return None
    texts = _text_parts(message)
    if not texts:
        return None
    joined = " ".join(t.strip() for t in texts if t.strip())
    if joined.startswith(("Rejected:", "Rejected without executing any action:")):
        return joined[:160]
    if "<rejection>" in joined or "Return one complete move_to" in joined:
        return joined[:160]
    return None


@dataclass(frozen=True)
class ObservationGroup:
    obs_id: str
    start_idx: int
    end_idx: int  # exclusive


def partition_observation_groups(messages: list[dict[str, Any]]) -> list[ObservationGroup]:
    """Group messages[1:] into contiguous physical-observation segments.

    A new group starts at each `user` message carrying an `image_url` part whose
    `observation_id` has not been seen yet. Visual-query feedback messages share
    the same `observation_id` and therefore stay inside their parent group.
    """
    starts: list[tuple[int, str]] = []
    seen: set[str] = set()
    for idx in range(1, len(messages)):
        msg = messages[idx]
        if msg.get("role") != "user" or not _has_image_part(msg):
            continue
        ids = observation_ids([msg])
        if ids and ids[0] not in seen:
            seen.add(ids[0])
            starts.append((idx, ids[0]))
    groups: list[ObservationGroup] = []
    for i, (start_idx, obs_id) in enumerate(starts):
        end_idx = starts[i + 1][0] if i + 1 < len(starts) else len(messages)
        groups.append(ObservationGroup(obs_id=obs_id, start_idx=start_idx, end_idx=end_idx))
    return groups


def build_stage_snapshot(
    messages: list[dict[str, Any]],
    folded_groups: list[ObservationGroup],
    *,
    task: str,
    stage_index: int,
    stage_stride: int,
    max_actions: int = 24,
    max_landmarks: int = 12,
    max_errors: int = 6,
    max_snapshot_bytes: int = 4096,
) -> dict[str, Any]:
    """Deterministically fold earlier observation groups into a bounded stage snapshot v_m."""
    actions: list[dict[str, Any]] = []
    landmarks: list[dict[str, Any]] = []
    errors: list[str] = []
    total_actions = 0
    total_queries = 0
    total_rejections = 0
    latest_state: dict[str, Any] = {}

    for grp in folded_groups:
        obs_state = _extract_observation_state(messages[grp.start_idx])
        if obs_state:
            latest_state = obs_state
        pending_action: dict[str, Any] | None = None
        for idx in range(grp.start_idx + 1, grp.end_idx):
            msg = messages[idx]
            role = msg.get("role")
            if role == "assistant":
                pending_action = _extract_assistant_action(msg)
                continue
            if role != "user":
                continue
            outcome = _extract_execution_outcome(msg)
            if outcome is not None:
                total_actions += 1
                entry: dict[str, Any] = {"obs": grp.obs_id}
                if pending_action:
                    entry.update(pending_action)
                entry.update(outcome)
                actions.append(entry)
                if outcome.get("error"):
                    errors.append(f"{grp.obs_id}: {str(outcome['error'])[:120]}")
                pending_action = None
                continue
            landmark = _extract_visual_query_landmark(msg, grp.obs_id)
            if landmark is not None:
                total_queries += 1
                landmarks.append(landmark)
                pending_action = None
                continue
            rej = _extract_rejection_error(msg)
            if rej is not None:
                total_rejections += 1
                errors.append(f"{grp.obs_id}: {rej}")
                pending_action = None

    snapshot: dict[str, Any] = {
        "schema_version": STAGE_SNAPSHOT_SCHEMA,
        "task": task,
        "stage_index": stage_index,
        "stage_stride": stage_stride,
        "compacted_observations": len(folded_groups),
        "observation_range": (
            [folded_groups[0].obs_id, folded_groups[-1].obs_id] if folded_groups else []
        ),
        "totals": {
            "actions": total_actions,
            "queries": total_queries,
            "rejections": total_rejections,
        },
        "latest_state": latest_state,
        "confirmed_landmarks": landmarks[-max_landmarks:],
        "recent_actions": actions[-max_actions:],
        "recent_errors": errors[-max_errors:],
    }

    # Enforce strict UTF-8 byte ceiling by dropping oldest atomic items first (never mid-item).
    def encoded_len(obj: dict[str, Any]) -> int:
        return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    while encoded_len(snapshot) > max_snapshot_bytes:
        if len(snapshot["recent_actions"]) > 1:
            snapshot["recent_actions"].pop(0)
        elif len(snapshot["confirmed_landmarks"]) > 1:
            snapshot["confirmed_landmarks"].pop(0)
        elif len(snapshot["recent_errors"]) > 1:
            snapshot["recent_errors"].pop(0)
        elif snapshot["recent_actions"]:
            snapshot["recent_actions"].pop(0)
        elif snapshot["confirmed_landmarks"]:
            snapshot["confirmed_landmarks"].pop(0)
        elif snapshot["recent_errors"]:
            snapshot["recent_errors"].pop(0)
        else:
            break
    return snapshot


def format_stage_snapshot_message(
    snapshot: dict[str, Any], *, xml_mode: bool = False
) -> dict[str, Any]:
    """Render Block 2 stage snapshot as a deterministic user message."""
    compact_json = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
    if xml_mode:
        body = f"<stage_snapshot>{compact_json}</stage_snapshot>\n{_SNAPSHOT_NOTICE}"
    else:
        body = f"{_SNAPSHOT_NOTICE}\n{compact_json}"
    return {"role": "user", "content": [{"type": "text", "text": body}]}


@dataclass(frozen=True)
class StageEvidence:
    """Public feedback from the just-completed stage, available before selecting a new stride."""

    folded: int
    previous_stride: int
    interruptions: int
    errors: int
    queries: int
    displacement_mm: float | None
    gripper_change_mm: float | None


def _raw_execution_payload(message: dict[str, Any]) -> dict[str, Any] | None:
    """Return raw execution receipt payload for evidence accounting without altering snapshots."""
    if not _is_execution_receipt(message):
        return None
    for raw in _text_parts(message):
        parsed = _try_parse_json(raw)
        if isinstance(parsed, dict) and isinstance(parsed.get("execution"), dict):
            return parsed["execution"]
        xml_fb = _parse_xml_fragment(raw, _XML_FEEDBACK_RE)
        if isinstance(xml_fb, dict):
            ex = xml_fb.get("execution")
            return ex if isinstance(ex, dict) else xml_fb
    return {}


_NORMAL_TERMINATIONS = frozenset({"completed", "ok", "success", "done", "path_complete"})


def _is_interrupted_execution(fb: dict[str, Any]) -> bool:
    interrupted = fb.get("interrupted")
    if isinstance(interrupted, str):
        if interrupted.strip().lower() in {"true", "1", "yes"}:
            return True
    elif interrupted:
        return True
    term = fb.get("termination")
    if isinstance(term, str):
        norm = term.strip().lower()
        if norm and norm not in _NORMAL_TERMINATIONS:
            return True
    req = fb.get("requested_ticks")
    exe = fb.get("executed_ticks")
    try:
        if req is not None and exe is not None and int(exe) < int(req):
            return True
    except (TypeError, ValueError):
        pass
    return False


def _is_completion_query_reply(messages: list[dict[str, Any]], idx: int) -> bool:
    if idx <= 0 or messages[idx - 1].get("role") != "assistant":
        return False
    act = _extract_assistant_action(messages[idx - 1])
    if not (isinstance(act, dict) and act.get("stage") == "check_task_completion"):
        return False
    texts = _text_parts(messages[idx])
    if not texts:
        return False
    first = texts[0].lstrip().lower()
    if first.startswith("rejected") or "<rejection" in first:
        return False
    return True


def _stage_evidence(
    messages: list[dict[str, Any]],
    groups: list[ObservationGroup],
    start: int,
    end: int,
) -> StageEvidence:
    previous = groups[start:end]
    interruptions = 0
    errors = 0
    queries = 0
    for g in previous:
        for idx in range(g.start_idx + 1, g.end_idx):
            msg = messages[idx]
            if msg.get("role") != "user":
                continue
            raw_fb = _raw_execution_payload(msg)
            if raw_fb is not None:
                if _is_interrupted_execution(raw_fb):
                    interruptions += 1
                if raw_fb.get("error"):
                    errors += 1
            elif _has_image_part(msg) or _is_completion_query_reply(messages, idx):
                queries += 1
    first, last = (_extract_observation_state(messages[groups[i].start_idx]) for i in (start, end))
    a, b = (x.get("eef_position_mm") for x in (first, last))
    u, v = (x.get("gripper_open_width_mm") for x in (first, last))
    return StageEvidence(
        folded=end,
        previous_stride=end - start,
        interruptions=interruptions,
        errors=errors,
        queries=queries,
        displacement_mm=math.dist(a, b) if a and b and len(a) == len(b) == 3 else None,
        gripper_change_mm=v - u if u is not None and v is not None else None,
    )


class FourBlockContextSerializer:
    """Build volatility-ordered 4-block wire messages from lossless audit history.

    Modes:
      - `prefix_stable` (K = inf):
          Block 1 (static system + optional static session anchor) +
          Block 3/4 (lossless append-only turns). Zero in-place mutation or eviction.
      - `stage_compact` (K = stage_stride, default 6):
          Block 1 (bit-identical across rollovers) +
          Block 2 (deterministic Stage Snapshot v_m, refreshed only every K observations) +
          Block 3/4 (strictly append-only turns within the current K-observation stage).
    """

    def __init__(
        self,
        *,
        task: str,
        layout: str = "stage_compact",
        stage_stride: int = 6,
        include_init_image: bool = False,
        xml_mode: bool = False,
        max_snapshot_bytes: int = 4096,
        stride_policy: Callable[[StageEvidence], int] | None = None,
    ) -> None:
        if layout not in ("prefix_stable", "stage_compact"):
            raise ValueError(f"unsupported four-block layout: {layout}")
        if type(stage_stride) is not int or stage_stride < 1:
            raise ValueError("stage_stride must be a positive integer")
        if type(max_snapshot_bytes) is not int or max_snapshot_bytes < 512:
            raise ValueError("max_snapshot_bytes must be >= 512")
        if stride_policy is not None:
            if layout != "stage_compact":
                raise ValueError("stride_policy requires stage_compact")
            if not callable(stride_policy):
                raise ValueError("stride_policy must be callable")
        self.task = task
        self.layout = layout
        self.stride_policy = stride_policy
        self._stage_start = 0
        self._observations_seen = 0
        self.stage_stride = stage_stride
        self._snapshot_stride = stage_stride
        self.include_init_image = bool(include_init_image)
        self.xml_mode = bool(xml_mode)
        self.max_snapshot_bytes = max_snapshot_bytes
        self.last_stage_index = 0
        self.rollovers = 0
        self._cached_stage_index: int | None = None
        self._cached_folded_count: int = 0
        self._cached_snapshot_msg: dict[str, Any] | None = None
        self._cached_snapshot_bytes: int = 0

    def _build_block1(
        self,
        messages: list[dict[str, Any]],
        groups: list[ObservationGroup],
        attempt_context: tuple[dict[str, Any], ...] | list[dict[str, Any]] = (),
    ) -> list[dict[str, Any]]:
        block1: list[dict[str, Any]] = [copy.deepcopy(messages[0])]
        static_parts: list[dict[str, Any]] = []
        if attempt_context:
            static_parts.extend(copy.deepcopy(list(attempt_context)))
        if self.include_init_image and groups:
            init_img = _first_image_part(messages[groups[0].start_idx])
            if init_img is not None:
                static_parts.append(
                    {
                        "type": "text",
                        "text": (
                            f"Initial episode scene reference for task: {self.task}. "
                            "Use live observations below for current robot state and pixels."
                        ),
                    }
                )
                static_parts.append(init_img)
        if static_parts:
            block1.append({"role": "user", "content": static_parts})
        return block1

    @staticmethod
    def _append_text_tail(message: dict[str, Any], extra_text: str) -> dict[str, Any]:
        out = copy.deepcopy(message)
        content = out.get("content")
        if isinstance(content, list):
            out["content"] = [*content, {"type": "text", "text": extra_text}]
        elif isinstance(content, str):
            out["content"] = content + "\n" + extra_text
        else:
            out["content"] = [{"type": "text", "text": extra_text}]
        return out

    def build_wire(
        self,
        messages: list[dict[str, Any]],
        *,
        attempt_context: tuple[dict[str, Any], ...] | list[dict[str, Any]] = (),
        boundary_hint: str | None = None,
        bind_observation_ids: bool = True,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if not messages or messages[0].get("role") != "system":
            raise ValueError("messages must begin with a system message")
        groups = partition_observation_groups(messages)
        if not groups:
            raise ValueError("policy request has no physical observation ID")

        block1 = self._build_block1(messages, groups, attempt_context=attempt_context)
        n_obs = len(groups)

        if self.layout == "prefix_stable":
            stage_index = 0
            folded_count = 0
            stage_start_idx = groups[0].start_idx
            block2: list[dict[str, Any]] = []
            snapshot_bytes = 0
        else:
            if self.stride_policy is None:
                stage_index = (n_obs - 1) // self.stage_stride
                folded_count = stage_index * self.stage_stride
            else:
                # Lock each stride choice for its entire stage, including repeat visual queries.
                if n_obs not in {self._observations_seen, self._observations_seen + 1}:
                    raise ValueError("dynamic context requires sequential observations")
                stage_index = self.last_stage_index
                if n_obs > self._stage_start + self.stage_stride:
                    evidence = _stage_evidence(messages, groups, self._stage_start, n_obs - 1)
                    stride = self.stride_policy(evidence)
                    if type(stride) is not int or stride < 1:
                        raise ValueError("policy stride must be a positive integer")
                    # Describe the stage just folded; the next interval is an internal
                    # scheduling decision and must not change this executor request.
                    self._snapshot_stride = evidence.previous_stride
                    self._stage_start = n_obs - 1
                    self.stage_stride = stride
                    stage_index += 1
                self._observations_seen = n_obs
                folded_count = self._stage_start
            stage_start_idx = groups[folded_count].start_idx
            if stage_index == 0:
                block2 = []
                snapshot_bytes = 0
            else:
                if (
                    self._cached_stage_index != stage_index
                    or self._cached_folded_count != folded_count
                    or self._cached_snapshot_msg is None
                ):
                    snap = build_stage_snapshot(
                        messages,
                        groups[:folded_count],
                        task=self.task,
                        stage_index=stage_index,
                        stage_stride=(
                            self.stage_stride
                            if self.stride_policy is None
                            else self._snapshot_stride
                        ),
                        max_snapshot_bytes=self.max_snapshot_bytes,
                    )
                    snap_msg = format_stage_snapshot_message(snap, xml_mode=self.xml_mode)
                    self._cached_stage_index = stage_index
                    self._cached_folded_count = folded_count
                    self._cached_snapshot_msg = snap_msg
                    self._cached_snapshot_bytes = len(
                        snap_msg["content"][0]["text"].encode("utf-8")
                    )
                block2 = [copy.deepcopy(self._cached_snapshot_msg)]
                snapshot_bytes = self._cached_snapshot_bytes

        # Map each message index in Block 3+4 to its governing physical observation_id.
        obs_by_index: dict[int, str] = {}
        for grp in groups[folded_count:]:
            for idx in range(grp.start_idx, grp.end_idx):
                obs_by_index[idx] = grp.obs_id

        tail: list[dict[str, Any]] = []
        for idx in range(stage_start_idx, len(messages)):
            msg = copy.deepcopy(messages[idx])
            if (
                bind_observation_ids
                and msg.get("role") == "user"
                and not _is_execution_receipt(msg)
                and idx in obs_by_index
            ):
                msg = self._append_text_tail(msg, observation_reminder(obs_by_index[idx]))
            tail.append(msg)

        if boundary_hint and tail:
            tail[-1] = self._append_text_tail(tail[-1], boundary_hint)

        wire = block1 + block2 + tail
        rolled_over = stage_index > self.last_stage_index
        if rolled_over:
            self.rollovers += 1
        self.last_stage_index = stage_index

        meta = {
            "layout": self.layout,
            "stage_index": stage_index,
            "stage_stride": None if self.layout == "prefix_stable" else self.stage_stride,
            "total_observations": n_obs,
            "active_observations": n_obs - folded_count,
            "compacted_observations": folded_count,
            "rolled_over": rolled_over,
            "rollovers": self.rollovers,
            "snapshot_bytes": snapshot_bytes,
            "block1_messages": len(block1),
            "block1_sha256": canonical_messages_sha256(block1),
            "prefix_sha256": canonical_messages_sha256(wire[:-1]),
        }
        return wire, meta

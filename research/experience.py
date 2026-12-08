"""Distilled skill-structured experience library (v2) with strict provenance & anti-leakage.

Key upgrades over v1 DemoLibrary:
1. Selects gripper-transition keyframes instead of naive first/middle/last frames.
2. Supports text-only (0-image) and single-keyframe (1-image) ablation modes.
3. Enforces explicit family / task / initial-state split exclusions to prevent leakage.
4. Separates measured success facts from failure traps (failure traps require explicit
   failure provenance records and are never fabricated from success-only traces).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from eta0.harness import text
from eta0.request_harness import PROTOCOL, image_url

EXPERIENCE_SCHEMA = "distilled-experience-v2"


def extract_gripper_transitions(controller_records: list[dict]) -> list[dict]:
    """Identify exact action indices where gripper command changes state."""
    transitions = []
    previous_cmd = None
    for idx, rec in enumerate(controller_records):
        end = rec.get("result") or {}
        req = end.get("requested_final_pose") or {}
        cmd = req.get("gripper_command")
        if cmd is None:
            continue
        if previous_cmd is not None and cmd != previous_cmd:
            before = (end.get("before_eef_pose_base") or {}).get("position_m")
            after = (end.get("actual_eef_pose_base") or {}).get("position_m")
            disp = (
                [round((a - b) * 1000.0, 1) for b, a in zip(before, after, strict=True)]
                if isinstance(before, list)
                and isinstance(after, list)
                and len(before) == len(after)
                else None
            )
            transitions.append(
                {
                    "action_index": idx,
                    "before_action": idx + 1,
                    "from_gripper": previous_cmd,
                    "to_gripper": cmd,
                    "stage": (rec.get("action") or {}).get("stage"),
                    "executed_ticks": end.get("executed_ticks"),
                    "measured_displacement_mm": disp,
                    "termination": end.get("termination"),
                }
            )
        previous_cmd = cmd
    return transitions


def infer_skill_family(goal: str) -> str:
    """Deterministic coarse manipulation-skill family label for cross-task matching."""
    low = goal.casefold()
    if any(k in low for k in ("drawer", "microwave", "cabinet")) and any(
        k in low for k in ("open", "close", "in the", "inside")
    ):
        return "articulated_container"
    if "turn on" in low or "stove" in low and ("knob" in low or "turn" in low):
        return "appliance_actuation"
    if "push" in low:
        return "planar_push"
    if "both" in low or (" and " in low and any(k in low for k in ("mug", "pot", "put", "place"))):
        return "multi_object_placement"
    if any(k in low for k in ("rack", "caddy", "compartment")):
        return "precision_insertion"
    return "pick_and_place"


class DistilledExperienceLibrary:
    """Hash-verified, cross-task-isolated distilled experience bank."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()
        self.root = self.path.parent
        raw = self.path.read_bytes()
        self.digest = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw.decode("utf-8"))
        if data.get("schema_version") != EXPERIENCE_SCHEMA or data.get("protocol") != PROTOCOL:
            raise ValueError("incompatible v2 experience library")
        self.entries: dict[str, dict] = {}
        for row in data.get("cards", []):
            cid = row["id"]
            if cid in self.entries:
                raise ValueError(f"duplicate experience card: {cid}")
            if row.get("outcome") != "native_success":
                raise ValueError(f"experience card must come from native_success: {cid}")
            # Enforce honesty: failure_traps must be empty unless backed by failure_sources.
            if row.get("failure_traps") and not row.get("failure_sources"):
                raise ValueError(
                    f"experience card {cid} has failure_traps without failure_sources provenance"
                )
            self.entries[cid] = row

    def candidates(
        self,
        goal: str,
        *,
        exclude_initial_state_sha256: str | None = None,
        exclude_task_names: set[str] | frozenset[str] = frozenset(),
        exclude_families: set[str] | frozenset[str] = frozenset(),
        limit: int = 6,
    ) -> list[dict]:
        target_family = infer_skill_family(goal)
        eligible = []
        for row in self.entries.values():
            if exclude_initial_state_sha256 and (
                row.get("initial_state_sha256") == exclude_initial_state_sha256
            ):
                continue
            if row.get("task_name") in exclude_task_names:
                continue
            if row.get("skill_family") in exclude_families:
                continue
            same_family = 1 if row.get("skill_family") == target_family else 0
            eligible.append((same_family, row["id"], row))
        eligible.sort(key=lambda item: (-item[0], item[1]))
        return [
            {
                "id": r["id"],
                "skill_family": r["skill_family"],
                "goal": r["goal"],
                "stage_rhythm": r.get("stage_rhythm", []),
                "observed_preconditions": r.get("observed_preconditions", []),
            }
            for _, _, r in eligible[:limit]
        ]

    def render(self, card_id: str, *, mode: str = "text_only") -> list[dict]:
        if mode not in {"text_only", "one_keyframe"}:
            raise ValueError(f"unsupported render mode: {mode}")
        row = self.entries[card_id]
        payload = {
            "kind": "distilled_experience_card_v2",
            "card_id": card_id,
            "skill_family": row["skill_family"],
            "source_goal": row["goal"],
            "outcome": "native_success",
            "observed_preconditions": row.get("observed_preconditions", []),
            "stage_rhythm": row.get("stage_rhythm", []),
            "gripper_transitions": row.get("gripper_transitions", []),
            "limits": (
                "Distilled from a different historical scene. Use only manipulation ordering "
                "and gripper rhythm; never copy coordinates, poses, or assume current contact."
            ),
        }
        if row.get("failure_traps") and row.get("failure_sources"):
            payload["verified_failure_traps"] = row["failure_traps"]
        parts = [text(payload)]
        if mode == "one_keyframe" and row.get("keyframe"):
            from PIL import Image

            kf = row["keyframe"]
            img_path = (self.root / kf["file"]).resolve()
            if (
                not img_path.is_relative_to(self.root)
                or hashlib.sha256(img_path.read_bytes()).hexdigest() != kf["sha256"]
            ):
                raise ValueError("experience keyframe provenance mismatch")
            with Image.open(img_path) as img:
                parts.extend(
                    [
                        text(
                            f"Historical gripper-transition keyframe before action "
                            f"{kf['before_action']} ({kf.get('transition_label', 'transition')})"
                        ),
                        image_url(img),
                    ]
                )
        return parts

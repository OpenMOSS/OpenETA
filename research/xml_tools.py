"""XML protocols for research-v2:

1. Lower executor (`OpenMOSS-Team/ETA0-preview-27B-1204`,
   https://huggingface.co/OpenMOSS-Team/ETA0-preview-27B-1204): exact
   `<action><stage>...</stage>...</action>`
   wire format verified against 48,055 supervised training/validation turns
   (whitespace-separated numeric vectors, nested `<knots><knot>`, no OpenAI `tools`,
   no `check_task_completion`).
2. Upper frontier VLM (`prepare_pragmatic` / `diagnose_stall`): Qwen3.5-style
   `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>`.
"""

from __future__ import annotations

import copy
import html
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from eta0 import visual_query
from eta0.harness import image_part, text
from eta0.tcp_overlay import render_tcp_overlay

PROMPT_PATH_1204 = Path(__file__).resolve().parent / "prompts/eta0_1204_xml_system.txt"
XML_REJECTION_NOTICE = (
    "Return one complete move_to, motion_traj, bbox, mark_point or finish XML "
    "with the exact documented schema for the current observation."
)
XML_OMITTED_IMAGE_NOTICE = (
    "[Earlier image omitted from this API request by the visual-history budget. "
    "Its accompanying text and metric feedback remain unchanged; "
    "use the current observation for pixel selection.]"
)
_XML_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
_TICK_FRAME_RE = re.compile(r"(?:tick|frame)(\d+)")

_QWEN_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([a-zA-Z0-9_]+)>\s*(.*?)\s*</function>\s*</tool_call>",
    re.DOTALL,
)
_QWEN_PARAM_RE = re.compile(
    r"<parameter=([a-zA-Z0-9_]+)>\s*(.*?)\s*</parameter>",
    re.DOTALL,
)

_GRIPPER_VALUES = frozenset({"open", "close", "hold"})
_STAGE_REQUIRED_FIELDS: dict[str, frozenset[str]] = {
    "move_to": frozenset(
        {
            "stage",
            "observation_id",
            "delta_position_mm",
            "delta_rotation_vector_deg",
            "gripper_command",
            "horizon_ticks",
        }
    ),
    "motion_traj": frozenset(
        {
            "stage",
            "schema_version",
            "observation_id",
            "coordinate_frame",
            "control_hz",
            "horizon_ticks",
            "gripper_command",
            "knots",
        }
    ),
    "finish": frozenset({"stage", "observation_id"}),
    "bbox": frozenset({"stage", "observation_id", "camera", "bbox_xyxy_px"}),
    "mark_point": frozenset({"stage", "observation_id", "camera", "point_xy_px"}),
}
_KNOT_REQUIRED_FIELDS = frozenset({"tick", "position_base_mm", "rotation_vector_deg"})


def load_eta0_1204_system_prompt() -> str:
    """Return the exact verified ETA0-preview-27B-1204 XML training system prompt."""
    return PROMPT_PATH_1204.read_text(encoding="utf-8")


def _q_to_rotvec_deg(quat_wxyz) -> list[float]:
    if not isinstance(quat_wxyz, (list, tuple)) or len(quat_wxyz) != 4:
        raise ValueError("quaternion_wxyz must have 4 numeric components")
    q = [float(v) for v in quat_wxyz]
    if any(not math.isfinite(v) for v in q):
        raise ValueError("non-finite quaternion")
    norm = math.sqrt(sum(v * v for v in q))
    if norm < 1e-8:
        raise ValueError("zero quaternion")
    q = [v / norm for v in q]
    if q[0] < 0 or (q[0] == 0 and next((v for v in q[1:] if v != 0), 1.0) < 0):
        q = [-v for v in q]
    vec_norm = math.sqrt(sum(v * v for v in q[1:]))
    if vec_norm < 1e-12:
        return [0.0, 0.0, 0.0]
    angle = math.degrees(2.0 * math.atan2(vec_norm, q[0]))
    out = []
    for v in q[1:]:
        y = round(v / vec_norm * angle, 1)
        out.append(0.0 if y == 0 else y)
    return out


def _normalize_xml_payload(obj):
    """Convert quaternion_wxyz -> rotation_vector_deg recursively without mutating caller data."""
    if isinstance(obj, list):
        return [_normalize_xml_payload(x) for x in obj]
    if isinstance(obj, tuple):
        return [_normalize_xml_payload(x) for x in obj]
    if not isinstance(obj, dict):
        return obj
    out = {}
    for k, v in obj.items():
        if k == "quaternion_wxyz":
            out["rotation_vector_deg"] = _q_to_rotvec_deg(v)
        else:
            out[k] = _normalize_xml_payload(v)
    return out


def feedback_xml(obj, root_name: str | None = None) -> str:
    """Exact XML serializer matching ETA0-preview-27B-1204's frozen `xml_protocol.py`.

    - Dict -> child elements (fallback `<entry key="...">` for non-XML keys)
    - List/Tuple -> `type="list"` attribute + `<item>` children
    - None -> `null="true"` attribute
    - Bool -> `'true'` / `'false'`
    - Finite float / int / str -> `str(v)`
    """
    resolved_root = root_name or (
        "observation"
        if isinstance(obj, dict) and "cameras" in obj and "observation_id" in obj
        else "feedback"
    )
    root = ET.Element(resolved_root)

    def fill(elem: ET.Element, value) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                key_str = str(k)
                if _XML_NAME_RE.fullmatch(key_str):
                    child = ET.SubElement(elem, key_str)
                else:
                    child = ET.SubElement(elem, "entry", key=key_str)
                fill(child, v)
        elif isinstance(value, (list, tuple)):
            elem.set("type", "list")
            for item in value:
                fill(ET.SubElement(elem, "item"), item)
        elif value is None:
            elem.set("null", "true")
        elif isinstance(value, bool):
            elem.text = "true" if value else "false"
        else:
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("non-finite value in XML feedback")
            elem.text = str(value)

    fill(root, obj)
    return ET.tostring(root, encoding="unicode")


def _extract_frame_number(obs_id: str, state: dict) -> int:
    if isinstance(state.get("frame"), int):
        return state["frame"]
    match = _TICK_FRAME_RE.search(obs_id)
    return int(match.group(1)) if match else 0


_CAMERA_CONVENTIONS = {
    "transform_direction": (
        "p_robot_base = T_robot_base_from_camera_optical_mm @ [p_camera_optical,1]"
    ),
    "unprojection": "p_camera_optical = depth_optical_mm * inverse(K_image_px) @ [u,v,1]",
    "pixel_origin": "top_left_integer_pixel_centres",
    "horizontal_image_mirror": True,
    "camera_optical_axes": (
        "right-handed +x optical right, +y down, +z forward; "
        "displayed image is horizontally mirrored"
    ),
    "translation_frame": "robot0_base",
    "depth_convention": "positive camera optical-axis millimetres, not Euclidean range",
}


def _round_1dp(value):
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, list):
        return [_round_1dp(v) for v in value]
    if isinstance(value, (int, float)):
        y = round(float(value), 1)
        return 0.0 if y == 0 else y
    return value


def _order_cameras(cameras: dict | None, *, reference_frame: str = "robot0_base") -> dict:
    if not isinstance(cameras, dict):
        return {}
    ordered = {}
    keys = [k for k in ("wrist", "external") if k in cameras] + [
        k for k in cameras if k not in ("wrist", "external")
    ]
    for k in keys:
        cam = copy.deepcopy(cameras[k])
        if isinstance(cam, dict):
            # Match exact key ordering observed across all 27,467 ETA0-1204 training observations.
            enriched = {}
            for first_key in ("K_image_px", "T_robot_base_from_camera_optical_mm"):
                if first_key in cam:
                    enriched[first_key] = cam[first_key]
            enriched["transform_direction"] = cam.get(
                "transform_direction", _CAMERA_CONVENTIONS["transform_direction"]
            )
            enriched["unprojection"] = cam.get("unprojection", _CAMERA_CONVENTIONS["unprojection"])
            if "image_size_wh" in cam:
                enriched["image_size_wh"] = cam["image_size_wh"]
            for conv_key in (
                "pixel_origin",
                "horizontal_image_mirror",
                "camera_optical_axes",
                "translation_frame",
                "depth_convention",
            ):
                default_val = (
                    reference_frame
                    if conv_key == "translation_frame"
                    else _CAMERA_CONVENTIONS[conv_key]
                )
                enriched[conv_key] = cam.get(conv_key, default_val)
            for extra_k, extra_v in cam.items():
                if extra_k not in enriched:
                    enriched[extra_k] = extra_v
            ordered[k] = enriched
        else:
            ordered[k] = cam
    return ordered


def write_xml_observation(observation, folder: Path, instruction: str):
    """Archive images and build the exact ETA0-1204 `<observation>` XML user message.

    Preserves `context["measured_state"] = observation.state` in the returned audit dict
    so `StallDetector` and audit logs continue working without modification.
    """
    overlay, metadata = render_tcp_overlay(
        observation.wrist_rgb, observation.wrist_camera, observation.robot
    )
    external_path, wrist_path = folder / "external.png", folder / "wrist_overlay.png"
    observation.external_rgb.save(external_path)
    observation.wrist_rgb.save(folder / "wrist_raw.png")
    overlay.save(wrist_path)
    (folder / "overlay.json").write_text(json.dumps(metadata, indent=2) + "\n")

    state = observation.state if isinstance(observation.state, dict) else {}
    raw_eef = state.get("eef_pose_base") if isinstance(state.get("eef_pose_base"), dict) else {}
    eef_xml = {}
    if "position_mm" in raw_eef:
        eef_xml["position_mm"] = _round_1dp(raw_eef["position_mm"])
    if "rotation_vector_deg" in state:
        eef_xml["rotation_vector_deg"] = _round_1dp(state["rotation_vector_deg"])
    elif "rotation_vector_deg" in raw_eef:
        eef_xml["rotation_vector_deg"] = _round_1dp(raw_eef["rotation_vector_deg"])
    elif "quaternion_wxyz" in raw_eef:
        eef_xml["rotation_vector_deg"] = _q_to_rotvec_deg(raw_eef["quaternion_wxyz"])

    prev_exec = _normalize_xml_payload(state.get("previous_execution"))
    if isinstance(prev_exec, dict):
        if "source" not in prev_exec:
            prev_exec = {"source": "measured_execution", **prev_exec}
        if (
            "gripper_open_width_mm" not in prev_exec
            and state.get("gripper_open_width_mm") is not None
        ):
            prev_exec["gripper_open_width_mm"] = _round_1dp(state.get("gripper_open_width_mm"))

    obs_payload = {
        "observation_id": observation.robot.observation_id,
        "frame": _extract_frame_number(observation.robot.observation_id, state),
        "task": instruction,
        "eef_pose_base": eef_xml,
        "gripper_open_width_mm": _round_1dp(state.get("gripper_open_width_mm")),
        "cameras": _order_cameras(
            state.get("cameras"), reference_frame=observation.robot.reference_frame
        ),
        "previous_execution": prev_exec,
        "wrist_overlay_notice": metadata["notice"],
    }
    xml_text = feedback_xml(obs_payload, root_name="observation")

    context = {
        "task": instruction,
        "observation_id": observation.robot.observation_id,
        "reference_frame": observation.robot.reference_frame,
        "measured_state": observation.state,
        "overlay_notice": metadata["notice"],
    }
    message = {
        "role": "user",
        "content": [
            text("external RGB"),
            image_part(external_path),
            text("wrist RGB with measured robot-base XYZ and jaw overlay"),
            image_part(wrist_path),
            text(xml_text),
        ],
    }
    return context, message


def _rewrite_query_instruction_to_xml(instruction_text: str) -> str:
    rewritten = instruction_text.replace(
        '{"stage":"bbox","observation_id":"CURRENT","camera":"wrist","bbox_xyxy_px":[x0,y0,x1,y1]}',
        "<action><stage>bbox</stage><observation_id>CURRENT</observation_id>"
        "<camera>wrist</camera><bbox_xyxy_px>x0 y0 x1 y1</bbox_xyxy_px></action>",
    )
    rewritten = rewritten.replace(
        '{"stage":"mark_point","observation_id":"CURRENT","camera":"wrist","point_xy_px":[u,v]}',
        "<action><stage>mark_point</stage><observation_id>CURRENT</observation_id>"
        "<camera>wrist</camera><point_xy_px>u v</point_xy_px></action>",
    )
    return rewritten


class XmlProtocolFormatter:
    """Formats harness feedback/omission/rejection messages to match ETA0-1204 training XML."""

    def __init__(self, *, gripper_width_mm_fn=None):
        self._gripper_width_mm_fn = gripper_width_mm_fn

    @staticmethod
    def format_omitted_image() -> dict:
        return text(XML_OMITTED_IMAGE_NOTICE)

    def format_execution(self, feedback: dict) -> list[dict]:
        payload = _normalize_xml_payload(copy.deepcopy(feedback))
        if (
            isinstance(payload, dict)
            and "gripper_open_width_mm" not in payload
            and callable(self._gripper_width_mm_fn)
        ):
            width = self._gripper_width_mm_fn()
            if width is not None:
                payload["gripper_open_width_mm"] = _round_1dp(width)
        return [text(feedback_xml({"execution": payload}, "feedback"))]

    @staticmethod
    def format_query_feedback(query_feedback: dict, *, queries_used: int, max_queries: int) -> dict:
        enriched = _normalize_xml_payload(copy.deepcopy(query_feedback))
        if isinstance(enriched.get("instruction"), str):
            enriched["instruction"] = _rewrite_query_instruction_to_xml(enriched["instruction"])
        enriched.setdefault("queries_used", queries_used)
        enriched.setdefault("queries_remaining", max(0, max_queries - queries_used))
        return text(feedback_xml(enriched, root_name="feedback"))

    @staticmethod
    def format_rejection(error: Exception | str) -> list[dict]:
        return [text(f"Rejected without executing any action: {error}. {XML_REJECTION_NOTICE}")]

    @staticmethod
    def format_finish_feedback(feedback: dict) -> list[dict]:
        return [
            text(feedback_xml(_normalize_xml_payload(feedback), root_name="feedback")),
            text(
                "The environment has not judged this task successful. "
                "Continue from the current measured observation."
            ),
        ]


class XmlQueryBackend:
    """Adapter for harness.run that suppresses duplicate JSON QUERY_NOTICE in XML mode."""

    QUERY_NOTICE = ""
    QUERY_STAGES = visual_query.QUERY_STAGES

    @staticmethod
    def query(action, observation):
        return visual_query.query(action, observation)


def _reject_disallowed_xml_constructs(raw: str) -> str:
    stripped = raw.strip()
    if not stripped:
        raise ValueError("empty XML action content")
    if stripped.startswith("```") or "```" in stripped:
        raise ValueError("markdown fences are forbidden in <action> XML")
    if "<?" in stripped or "<!--" in stripped or "<!DOCTYPE" in stripped.upper():
        raise ValueError("XML declarations, comments, and DOCTYPE are forbidden")
    if not (stripped.startswith("<action>") and stripped.endswith("</action>")):
        raise ValueError("final content must be exactly one <action>...</action> element")
    return stripped


def _ensure_no_attributes_or_mixed_text(elem: ET.Element) -> None:
    if elem.attrib:
        raise ValueError(f"XML attributes are forbidden on <{elem.tag}>")
    if len(elem):
        if elem.text and elem.text.strip():
            raise ValueError(f"unexpected text inside container <{elem.tag}>")
        for child in elem:
            if child.tail and child.tail.strip():
                raise ValueError(f"unexpected trailing text after <{child.tag}>")
            _ensure_no_attributes_or_mixed_text(child)


def _leaf_text(elem: ET.Element) -> str:
    if len(elem):
        raise ValueError(f"unexpected child elements inside leaf <{elem.tag}>")
    val = (elem.text or "").strip()
    if not val:
        raise ValueError(f"empty value for <{elem.tag}>")
    return val


def _parse_int(raw: str, name: str) -> int:
    if not re.fullmatch(r"[+-]?[0-9]+", raw):
        raise ValueError(f"{name} must be an integer, got {raw!r}")
    return int(raw)


def _parse_float_vector(raw: str, length: int, name: str) -> list[float]:
    if any(ch in raw for ch in "[](),"):
        raise ValueError(f"{name} must be whitespace-separated numbers without brackets or commas")
    parts = raw.split()
    if len(parts) != length:
        raise ValueError(f"{name} requires exactly {length} numbers, got {len(parts)}")
    values = []
    for tok in parts:
        try:
            v = float(tok)
        except ValueError as exc:
            raise ValueError(f"invalid float in {name}: {tok!r}") from exc
        if not math.isfinite(v):
            raise ValueError(f"non-finite float in {name}: {tok!r}")
        values.append(v)
    return values


def _parse_int_vector(raw: str, length: int, name: str) -> list[int]:
    if any(ch in raw for ch in "[](),"):
        raise ValueError(f"{name} must be whitespace-separated integers without brackets or commas")
    parts = raw.split()
    if len(parts) != length:
        raise ValueError(f"{name} requires exactly {length} integers, got {len(parts)}")
    return [_parse_int(tok, name) for tok in parts]


def _parse_knots(knots_elem: ET.Element) -> list[dict]:
    if not len(knots_elem):
        raise ValueError("<knots> must contain at least one <knot>")
    knots = []
    for knot_elem in knots_elem:
        if knot_elem.tag != "knot":
            raise ValueError(f"unexpected child <{knot_elem.tag}> inside <knots>")
        fields: dict[str, ET.Element] = {}
        for child in knot_elem:
            if child.tag in fields:
                raise ValueError(f"duplicate <{child.tag}> inside <knot>")
            fields[child.tag] = child
        if set(fields) != _KNOT_REQUIRED_FIELDS:
            raise ValueError(f"<knot> fields mismatch: {sorted(fields)}")
        tick = _parse_int(_leaf_text(fields["tick"]), "tick")
        if tick < 0:
            raise ValueError("knot tick must be >= 0")
        knots.append(
            {
                "tick": tick,
                "position_base_mm": _parse_float_vector(
                    _leaf_text(fields["position_base_mm"]), 3, "position_base_mm"
                ),
                "rotation_vector_deg": _parse_float_vector(
                    _leaf_text(fields["rotation_vector_deg"]), 3, "rotation_vector_deg"
                ),
            }
        )
    return knots


def parse_xml_action(content: str) -> dict:
    """Strictly parse one ETA0-preview-27B-1204 `<action>...</action>` XML element."""
    stripped = _reject_disallowed_xml_constructs(content)
    try:
        root = ET.fromstring(stripped)
    except ET.ParseError as exc:
        raise ValueError(f"malformed <action> XML: {exc}") from exc
    if root.tag != "action":
        raise ValueError(f"expected root <action>, got <{root.tag}>")
    _ensure_no_attributes_or_mixed_text(root)

    children: dict[str, ET.Element] = {}
    for child in root:
        if child.tag in children:
            raise ValueError(f"duplicate top-level tag <{child.tag}> in <action>")
        children[child.tag] = child

    if "stage" not in children:
        raise ValueError("missing <stage> in <action>")
    stage = _leaf_text(children["stage"])
    expected_fields = _STAGE_REQUIRED_FIELDS.get(stage)
    if expected_fields is None:
        raise ValueError(f"unsupported action stage: {stage}")
    if set(children) != expected_fields:
        raise ValueError(
            f"stage {stage} requires exact fields {sorted(expected_fields)}, got {sorted(children)}"
        )

    obs_id = _leaf_text(children["observation_id"])
    if stage == "finish":
        return {"stage": "finish", "observation_id": obs_id}
    if stage == "bbox":
        return {
            "stage": "bbox",
            "observation_id": obs_id,
            "camera": _leaf_text(children["camera"]),
            "bbox_xyxy_px": _parse_int_vector(
                _leaf_text(children["bbox_xyxy_px"]), 4, "bbox_xyxy_px"
            ),
        }
    if stage == "mark_point":
        return {
            "stage": "mark_point",
            "observation_id": obs_id,
            "camera": _leaf_text(children["camera"]),
            "point_xy_px": _parse_int_vector(_leaf_text(children["point_xy_px"]), 2, "point_xy_px"),
        }
    if stage == "move_to":
        gripper = _leaf_text(children["gripper_command"])
        if gripper not in _GRIPPER_VALUES:
            raise ValueError(f"invalid gripper_command: {gripper}")
        horizon = _parse_int(_leaf_text(children["horizon_ticks"]), "horizon_ticks")
        if not 1 <= horizon <= 60:
            raise ValueError(f"horizon_ticks out of range 1..60: {horizon}")
        return {
            "stage": "move_to",
            "observation_id": obs_id,
            "delta_position_mm": _parse_float_vector(
                _leaf_text(children["delta_position_mm"]), 3, "delta_position_mm"
            ),
            "delta_rotation_vector_deg": _parse_float_vector(
                _leaf_text(children["delta_rotation_vector_deg"]), 3, "delta_rotation_vector_deg"
            ),
            "gripper_command": gripper,
            "horizon_ticks": horizon,
        }

    # motion_traj
    schema_version = _leaf_text(children["schema_version"])
    if schema_version != "interactive-keynodes-mm-rotvec-v1":
        raise ValueError(f"invalid schema_version: {schema_version}")
    coord_frame = _leaf_text(children["coordinate_frame"])
    if coord_frame != "robot0_base":
        raise ValueError(f"invalid coordinate_frame: {coord_frame}")
    control_hz = _parse_int(_leaf_text(children["control_hz"]), "control_hz")
    if control_hz != 20:
        raise ValueError(f"invalid control_hz: {control_hz}")
    horizon = _parse_int(_leaf_text(children["horizon_ticks"]), "horizon_ticks")
    if not 1 <= horizon <= 60:
        raise ValueError(f"horizon_ticks out of range 1..60: {horizon}")
    gripper = _leaf_text(children["gripper_command"])
    if gripper not in _GRIPPER_VALUES:
        raise ValueError(f"invalid gripper_command: {gripper}")
    return {
        "stage": "motion_traj",
        "schema_version": schema_version,
        "observation_id": obs_id,
        "coordinate_frame": coord_frame,
        "control_hz": control_hz,
        "horizon_ticks": horizon,
        "gripper_command": gripper,
        "knots": _parse_knots(children["knots"]),
    }


def parse_executor_xml_message(message: dict) -> dict:
    """Decode an ETA0-preview-27B-1204 assistant message (`<action>...</action>`)."""
    return parse_xml_action(message.get("content") or "")


def parse_xml_tool_call(content: str) -> tuple[str, dict[str, str]]:
    """Parse strictly one Qwen3.5 upper-VLM `<tool_call><function=...></tool_call>` block."""
    if not isinstance(content, str) or not content.strip():
        raise ValueError("empty tool call content")
    matches = _QWEN_TOOL_CALL_RE.findall(content)
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one <tool_call><function=...> block, found {len(matches)}"
        )
    tool_name, body = matches[0]
    fields: dict[str, str] = {}
    pos = 0
    for match in _QWEN_PARAM_RE.finditer(body):
        between = body[pos : match.start()].strip()
        if between:
            raise ValueError("unexpected text or malformed tag inside <function>")
        param_name, raw_val = match.group(1), match.group(2)
        if param_name in fields:
            raise ValueError(f"duplicate XML parameter: {param_name}")
        fields[param_name] = html.unescape(raw_val).strip()
        pos = match.end()
    if body[pos:].strip():
        raise ValueError("unexpected trailing text or unclosed <parameter> inside <function>")
    if not fields:
        raise ValueError("empty <function> body")
    return tool_name, fields

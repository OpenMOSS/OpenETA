"""Unit & integration tests for 4-Block prefix-stable & stage-compacted context serialization."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from eta0 import harness
from eta0.prefix_context import (
    STAGE_SNAPSHOT_SCHEMA,
    FourBlockContextSerializer,
    build_stage_snapshot,
    canonical_messages_sha256,
    partition_observation_groups,
)
from eta0.rollout_context import HistoryCompactor
from eta0.tcp_overlay import CameraCalibration, RobotGeometry
from research.config import ResearchConfig, load_research_config
from research.run_pilot import build_command
from research.xml_tools import (
    XmlProtocolFormatter,
    XmlQueryBackend,
    feedback_xml,
    parse_executor_xml_message,
    write_xml_observation,
)


def _fake_image_part(tag: str) -> dict:
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,FAKE_{tag}"}}


def _json_obs_msg(obs_id: str, pos_mm: list[float], gripper_mm: float = 80.0) -> dict:
    payload = {
        "observation_id": obs_id,
        "task": "pick up the black bowl and place it on the plate",
        "measured_state": {
            "eef_pose_base": {"position_mm": pos_mm},
            "gripper_open_width_mm": gripper_mm,
        },
    }
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": json.dumps(payload)},
            _fake_image_part(f"{obs_id}_ext"),
            _fake_image_part(f"{obs_id}_wrist"),
        ],
    }


def _xml_obs_msg(obs_id: str, pos_mm: list[float], gripper_mm: float = 80.0) -> dict:
    xml_str = feedback_xml(
        {
            "observation_id": obs_id,
            "frame": int(obs_id.split("-")[-1]),
            "task": "pick up the black bowl and place it on the plate",
            "eef_pose_base": {"position_mm": pos_mm},
            "gripper_open_width_mm": gripper_mm,
            "cameras": {},
        },
        root_name="observation",
    )
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": "external RGB"},
            _fake_image_part(f"{obs_id}_ext"),
            {"type": "text", "text": "wrist RGB"},
            _fake_image_part(f"{obs_id}_wrist"),
            {"type": "text", "text": xml_str},
        ],
    }


def _xml_action_msg(obs_id: str, delta: list[float], gripper: str = "open") -> dict:
    dstr = " ".join(str(x) for x in delta)
    return {
        "role": "assistant",
        "content": (
            f"<action><stage>move_to</stage><observation_id>{obs_id}</observation_id>"
            f"<delta_position_mm>{dstr}</delta_position_mm>"
            "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
            f"<gripper_command>{gripper}</gripper_command><horizon_ticks>12</horizon_ticks></action>"
        ),
    }


def _xml_exec_msg(ticks: int = 12, gripper_mm: float = 79.5, interrupted: bool = False) -> dict:
    fmt = XmlProtocolFormatter()
    return {
        "role": "user",
        "content": fmt.format_execution(
            {
                "executed_ticks": ticks,
                "interrupted": interrupted,
                "gripper_open_width_mm": gripper_mm,
                "achieved_delta_mm": [10.0, -5.0, -20.0],
            }
        ),
    }


def _xml_mark_point_fb(obs_id: str, surface_mm: list[float], depth_mm: float = 412.3) -> dict:
    fmt = XmlProtocolFormatter()
    part = fmt.format_query_feedback(
        {
            "stage": "mark_point",
            "observation_id": obs_id,
            "camera": "external",
            "point_xy_px": [240, 180],
            "geometry_valid": True,
            "optical_depth_mm": depth_mm,
            "surface_point_reference_mm": surface_mm,
        },
        queries_used=1,
        max_queries=4,
    )
    return {"role": "user", "content": [part, _fake_image_part(f"{obs_id}_q1")]}


def test_prefix_stable_bit_identical_within_episode_and_system_never_mutated():
    """Prefix-Stable (K=inf): wire(t) is a bit-identical prefix of wire(t+1), system frozen."""
    sys_content = "STATIC SYSTEM PROMPT <observation_id>COPY_CURRENT</observation_id>"
    messages = [{"role": "system", "content": sys_content}]
    ser = FourBlockContextSerializer(
        task="pick up the black bowl and place it on the plate",
        layout="prefix_stable",
        xml_mode=True,
    )

    prev_wire = None
    block1_hashes = set()
    for step in range(10):
        obs_id = f"obs-{step:03d}"
        messages.append(_xml_obs_msg(obs_id, [100.0 + step * 5, -20.0, 250.0]))
        wire, meta = ser.build_wire(messages, bind_observation_ids=True)
        assert wire[0]["content"] == sys_content  # Block 1 never mutated!
        assert "For this call the current observation_id" not in wire[0]["content"]
        assert f'"{obs_id}"' in wire[-1]["content"][-1]["text"]
        assert meta["stage_index"] == 0
        assert meta["rollovers"] == 0
        assert meta["active_observations"] == step + 1
        block1_hashes.add(meta["block1_sha256"])

        if prev_wire is not None:
            # Strict prefix invariance: every message from prior turn is bit-identical!
            assert wire[: len(prev_wire)] == prev_wire
        prev_wire = wire

        # Mid-observation visual query must also preserve bit-identical prefix!
        messages.append(
            {
                "role": "assistant",
                "content": (
                    f"<action><stage>mark_point</stage><observation_id>{obs_id}</observation_id>"
                    "<camera>external</camera><point_xy_px>240 180</point_xy_px></action>"
                ),
            }
        )
        messages.append(_xml_mark_point_fb(obs_id, [120.5, -15.2, 42.1]))
        wire_q, _ = ser.build_wire(messages, bind_observation_ids=True)
        assert wire_q[: len(prev_wire)] == prev_wire
        prev_wire = wire_q

        # Action + execution receipt advance to next observation.
        messages.append(_xml_action_msg(obs_id, [10, -5, -20]))
        messages.append(_xml_exec_msg())

    assert len(block1_hashes) == 1
    # Ensure zero image eviction even at step 10 (> legacy keep_observations=8).
    image_count = sum(
        1
        for msg in prev_wire
        if isinstance(msg.get("content"), list)
        for part in msg["content"]
        if part.get("type") == "image_url"
    )
    assert image_count == 10 * 3  # 10 obs * (ext + wrist + query)


def test_stage_compact_k6_rollover_preserves_block1_and_within_stage_prefix():
    """Stage-C (K=6): bit-identical prefix within stages, bit-identical Block 1 across rollovers."""
    sys_content = "STATIC SYSTEM PROMPT"
    handoff = [{"type": "text", "text": "Confirmed slot binding: black bowl beside ramekin."}]
    messages = [{"role": "system", "content": sys_content}]
    ser = FourBlockContextSerializer(
        task="pick up the black bowl next to the ramekin and place it on the plate",
        layout="stage_compact",
        stage_stride=6,
        include_init_image=True,
        xml_mode=True,
    )

    stage_wires: dict[int, list[list[dict]]] = {}
    block1_hashes = set()
    rollover_steps = []

    for step in range(15):  # spans Stage 0 (0..5), Stage 1 (6..11), Stage 2 (12..14)
        obs_id = f"obs-{step:03d}"
        messages.append(_xml_obs_msg(obs_id, [100.0 + step, 10.0, 200.0 - step], gripper_mm=78.5))
        wire, meta = ser.build_wire(
            messages, attempt_context=handoff, bind_observation_ids=True
        )
        block1_hashes.add(meta["block1_sha256"])
        if meta["rolled_over"]:
            rollover_steps.append(step)

        st = meta["stage_index"]
        assert st == step // 6
        assert meta["active_observations"] == (step % 6) + 1
        assert meta["compacted_observations"] == st * 6

        stage_wires.setdefault(st, [])
        if stage_wires[st]:
            prev = stage_wires[st][-1]
            # Strict bit-identical prefix equality across consecutive turns inside a stage!
            assert wire[: len(prev)] == prev
        stage_wires[st].append(wire)

        # Add a visual query at step 2 and a rejection at step 4 so Stage 1 snapshot captures both.
        if step == 2:
            messages.append(
                {
                    "role": "assistant",
                    "content": (
                        f"<action><stage>mark_point</stage><observation_id>{obs_id}</observation_id>"
                        "<camera>external</camera><point_xy_px>240 180</point_xy_px></action>"
                    ),
                }
            )
            messages.append(_xml_mark_point_fb(obs_id, [145.6, -33.4, 28.9], depth_mm=510.2))
            wire_q, meta_q = ser.build_wire(
                messages, attempt_context=handoff, bind_observation_ids=True
            )
            assert wire_q[: len(wire)] == wire
            assert not meta_q["rolled_over"]
            stage_wires[st].append(wire_q)
        if step == 4:
            messages.append({"role": "assistant", "content": "<action>bad</action>"})
            messages.append(
                {
                    "role": "user",
                    "content": XmlProtocolFormatter.format_rejection("malformed XML"),
                }
            )
        messages.append(
            _xml_action_msg(obs_id, [15, 0, -10], gripper="close" if step == 5 else "open")
        )
        messages.append(_xml_exec_msg(ticks=10, gripper_mm=42.0 if step == 5 else 78.5))

    assert rollover_steps == [6, 12]
    # Block 1 (system + static handoff + pinned initial RGB) is bit-identical across all 3 stages.
    assert len(block1_hashes) == 1
    assert stage_wires[0][0][:2] == stage_wires[1][0][:2] == stage_wires[2][0][:2]

    # Inspect Stage 1 Block 2 deterministic snapshot content.
    snap_text = stage_wires[1][0][2]["content"][0]["text"]
    assert snap_text.startswith("<stage_snapshot>")
    snap_json = snap_text.split("<stage_snapshot>", 1)[1].split("</stage_snapshot>", 1)[0]
    snap = json.loads(snap_json)
    assert snap["schema_version"] == STAGE_SNAPSHOT_SCHEMA
    assert snap["stage_index"] == 1
    assert snap["compacted_observations"] == 6
    assert snap["observation_range"] == ["obs-000", "obs-005"]
    assert snap["totals"] == {"actions": 6, "queries": 1, "rejections": 1}
    assert snap["latest_state"]["observation_id"] == "obs-005"
    assert snap["latest_state"]["eef_position_mm"] == [105.0, 10.0, 195.0]
    assert snap["confirmed_landmarks"] == [
        {
            "obs": "obs-002",
            "stage": "mark_point",
            "cam": "external",
            "surface_mm": [145.6, -33.4, 28.9],
            "depth_mm": 510.2,
            "px": [240, 180],
        }
    ]
    assert len(snap["recent_actions"]) == 6
    assert snap["recent_actions"][-1]["gripper"] == "close"
    assert len(snap["recent_errors"]) == 1
    assert "malformed XML" in snap["recent_errors"][0]


def test_boundary_hint_isolated_in_block4_tail_after_images():
    """Ephemeral Arm 2a rescue hints sit strictly AFTER images in Block 4 so images stay cached."""
    messages = [
        {"role": "system", "content": "SYS"},
        _xml_obs_msg("obs-000", [0.0, 0.0, 200.0]),
        _xml_action_msg("obs-000", [10, 0, 0]),
        _xml_exec_msg(),
        _xml_obs_msg("obs-001", [10.0, 0.0, 200.0]),
    ]
    ser = FourBlockContextSerializer(
        task="task", layout="stage_compact", stage_stride=6, xml_mode=True
    )
    wire_hint, _ = ser.build_wire(
        messages,
        boundary_hint="RESCUE: move +40mm in +y toward the plate.",
        bind_observation_ids=True,
    )
    # Images in obs-001 MUST precede the ephemeral hint!
    obs1_parts = wire_hint[-1]["content"]
    assert obs1_parts[-1]["text"] == "RESCUE: move +40mm in +y toward the plate."
    img_indices = [i for i, p in enumerate(obs1_parts) if p.get("type") == "image_url"]
    assert img_indices and max(img_indices) < len(obs1_parts) - 1

    # Next turn without hint preserves prefix up to and including obs-001's images & id note.
    messages.append(_xml_action_msg("obs-001", [0, 40, 0]))
    messages.append(_xml_exec_msg())
    messages.append(_xml_obs_msg("obs-002", [10.0, 40.0, 200.0]))
    wire_next, _ = ser.build_wire(messages, boundary_hint=None, bind_observation_ids=True)
    assert wire_next[: len(wire_hint) - 1] == wire_hint[:-1]
    assert wire_next[len(wire_hint) - 1]["content"] == obs1_parts[:-1]


def test_stage_snapshot_byte_cap_drops_atomic_items_without_mid_item_truncation():
    """Snapshot byte budget drops oldest atomic actions cleanly without corrupting JSON."""
    messages = [{"role": "system", "content": "SYS"}]
    for i in range(20):
        oid = f"obs-{i:03d}"
        messages.append(_json_obs_msg(oid, [float(i), 0.0, 100.0]))
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "stage": "move_to",
                        "observation_id": oid,
                        "delta_position_mm": [10.0, -5.0, -2.0],
                        "gripper_command": "open",
                    }
                ),
            }
        )
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "execution": {
                                    "executed_ticks": 12,
                                    "delta_position_mm": [9.8, -4.9, -2.1],
                                    "stop_reason": "completed_segment",
                                }
                            }
                        ),
                    }
                ],
            }
        )
    groups = partition_observation_groups(messages)
    snap = build_stage_snapshot(
        messages,
        groups,
        task="long task",
        stage_index=3,
        stage_stride=6,
        max_snapshot_bytes=900,
    )
    encoded = json.dumps(snap, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    assert len(encoded) <= 900
    assert snap["totals"]["actions"] == 20
    assert len(snap["recent_actions"]) < 20
    # Newest action is preserved after dropping oldest.
    assert snap["recent_actions"][-1]["obs"] == "obs-019"


def _make_fake_benchmark(succeed_at_action: int = 14):
    """Create a lightweight fake benchmark compatible with harness.run + write_xml_observation."""
    K = [[256.0, 0.0, 128.0], [0.0, 256.0, 128.0], [0.0, 0.0, 1.0]]
    T = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.6],
        [0.0, 0.0, 0.0, 1.0],
    ]

    class FakeBench:
        def __init__(self):
            self.step = 0
            self.completion = None

        def success(self):
            return self.step >= succeed_at_action

        def observe(self):
            oid = f"obs-{self.step:03d}"
            img = Image.fromarray(np.full((64, 64, 3), 120 + self.step, dtype=np.uint8))
            cam = CameraCalibration(
                observation_id=oid,
                reference_frame="robot0_base",
                image_size_wh=(64, 64),
                K_image_px=np.array(K),
                T_reference_from_camera_optical=np.array(T),
            )
            robot = RobotGeometry(
                observation_id=oid,
                reference_frame="robot0_base",
                tcp_reference_m=np.array([0.0, 0.0, 0.25]),
                pose_origin="fake_sim",
            )
            state = {
                "frame": self.step,
                "eef_pose_base": {
                    "position_mm": [float(self.step * 10), 0.0, 250.0],
                    "rotation_vector_deg": [0.0, 0.0, 0.0],
                },
                "gripper_open_width_mm": 80.0,
                "cameras": {},
            }
            return SimpleNamespace(
                external_rgb=img,
                wrist_rgb=img,
                wrist_camera=cam,
                external_camera=cam,
                robot=robot,
                state=state,
            )

        def validate_action(self, action, observation):
            assert action["observation_id"] == observation.robot.observation_id

        def execute(self, action):
            self.step += 1
            return {
                "executed_ticks": 10,
                "interrupted": False,
                "gripper_open_width_mm": 80.0,
            }

    return FakeBench()


def test_harness_integration_stage_compact_k6_xml(tmp_path):
    """End-to-end harness.run test across 14 actions (2 rollovers at K=6) with XML + compactor."""
    bench = _make_fake_benchmark(succeed_at_action=14)
    seen_wires: list[list[dict]] = []

    def fake_policy(wire):
        seen_wires.append(wire)
        # Extract current obs id from tail note.
        tail_text = wire[-1]["content"][-1]["text"]
        obs_id = tail_text.split('"')[1]
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": (
                            f"<action><stage>move_to</stage><observation_id>{obs_id}</observation_id>"
                            "<delta_position_mm>10 0 0</delta_position_mm>"
                            "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
                            "<gripper_command>open</gripper_command>"
                            "<horizon_ticks>10</horizon_ticks></action>"
                        ),
                    },
                }
            ]
        }

    compactor = HistoryCompactor(
        task="test task",
        count_tokens=lambda msgs: len(json.dumps(msgs)) // 4,
        summarize=lambda *a, **kw: pytest.fail("LLM compactor must not fire under normal K=6"),
        threshold=200000,
    )
    res = harness.run(
        bench,
        fake_policy,
        instruction="test task",
        action_prompt="STATIC XML SYSTEM <observation_id>COPY_CURRENT</observation_id>",
        output_dir=tmp_path / "run_stage_c",
        max_calls=40,
        max_actions=20,
        bind_observation_ids=True,
        context_compactor=compactor,
        message_parser=parse_executor_xml_message,
        protocol_formatter=XmlProtocolFormatter(),
        observation_writer=write_xml_observation,
        query_backend=XmlQueryBackend,
        context_layout="stage_compact",
        stage_stride=6,
    )

    assert res["reason"] == "native_success"
    assert res["success"] is True
    assert res["actions"] == 14
    assert res["context_layout"] == "stage_compact"
    assert res["stage_stride"] == 6
    assert res["stage_rollovers"] == 2
    assert len(seen_wires) == 14

    # Block 1 system prompt NEVER mutated across all 14 calls!
    sys_hashes = {canonical_messages_sha256([w[0]]) for w in seen_wires}
    assert len(sys_hashes) == 1
    assert "COPY_CURRENT" in seen_wires[0][0]["content"]

    # Within every stage (0..5, 6..11, 12..13), consecutive calls are bit-identical prefixes!
    for stage_start, stage_end in ((0, 6), (6, 12), (12, 14)):
        for t in range(stage_start + 1, stage_end):
            prev = seen_wires[t - 1]
            curr = seen_wires[t]
            assert curr[: len(prev)] == prev

    # Check rollover events written to events.jsonl.
    events = [
        json.loads(line)
        for line in (tmp_path / "run_stage_c/events.jsonl").read_text().splitlines()
    ]
    rollovers = [e for e in events if e["event"] == "context_stage_rollover"]
    assert len(rollovers) == 2
    assert [r["stage_index"] for r in rollovers] == [1, 2]
    assert [r["compacted_observations"] for r in rollovers] == [6, 12]


def test_harness_legacy_mode_preserves_backward_compatibility(tmp_path):
    """Default context_layout='legacy' keeps exact existing bind_observation_examples behavior."""
    bench = _make_fake_benchmark(succeed_at_action=2)
    seen_wires: list[list[dict]] = []

    def fake_policy(wire):
        seen_wires.append(wire)
        obs_id = f"obs-{len(seen_wires) - 1:03d}"
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": (
                            f"<action><stage>move_to</stage><observation_id>{obs_id}</observation_id>"
                            "<delta_position_mm>10 0 0</delta_position_mm>"
                            "<delta_rotation_vector_deg>0 0 0</delta_rotation_vector_deg>"
                            "<gripper_command>open</gripper_command>"
                            "<horizon_ticks>10</horizon_ticks></action>"
                        ),
                    },
                }
            ]
        }

    res = harness.run(
        bench,
        fake_policy,
        instruction="test task",
        action_prompt="LEGACY SYSTEM <observation_id>COPY_CURRENT</observation_id>",
        output_dir=tmp_path / "run_legacy",
        max_calls=10,
        max_actions=5,
        bind_observation_ids=True,
        message_parser=parse_executor_xml_message,
        protocol_formatter=XmlProtocolFormatter(),
        observation_writer=write_xml_observation,
        query_backend=XmlQueryBackend,
    )
    assert res["success"] is True
    assert "context_layout" not in res
    assert "<observation_id>obs-000</observation_id>" in seen_wires[0][0]["content"]
    assert "<observation_id>obs-001</observation_id>" in seen_wires[1][0]["content"]


def test_research_config_and_run_pilot_context_layout_options(tmp_path):
    cfg_path = tmp_path / "arm_stage_c.json"
    cfg_path.write_text(
        json.dumps(
            {
                "schema_version": "research-v2-config-v1",
                "arm_name": "arm0_stage_c_k6",
                "routing_mode": "always_direct",
                "executor_protocol": "xml_action",
                "context_layout": "stage_compact",
                "stage_stride": 6,
                "include_init_image": True,
            }
        )
    )
    cfg = load_research_config(cfg_path)
    assert cfg.context_layout == "stage_compact"
    assert cfg.stage_stride == 6
    assert cfg.include_init_image is True

    with pytest.raises(ValueError, match="context_layout"):
        ResearchConfig(context_layout="sliding_window_bad")
    with pytest.raises(ValueError, match="stage_stride"):
        ResearchConfig(stage_stride=0)

    case = SimpleNamespace(case_id="ctrl-goal-00", suite="libero_goal", task_id=0, initial_index=0)
    cmd = build_command(
        sim_python="python3",
        case=case,
        manifest_path=Path("/tmp/m.json"),
        config_path=cfg_path,
        client_path=Path("/tmp/c.json"),
        boyue_config=None,
        libero_root=None,
        output_dir=Path("/tmp/out"),
        seed=1234,
        context_layout="stage_compact",
        stage_stride=6,
        include_init_image=False,
    )
    assert "--context-layout" in cmd and "stage_compact" in cmd
    assert "--stage-stride" in cmd and "6" in cmd
    assert "--no-include-init-image" in cmd

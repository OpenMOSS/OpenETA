"""Regression & unit tests for dual-system v2 harness, LIBERO-Pragmatics, and SlotOracle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from eta0.harness import Observation, run
from eta0.rollout_context import bind_observation_examples
from examples.hierarchy_demo import TwoStageRobot
from research.config import RESEARCH_CONFIG_SCHEMA, ResearchConfig, load_research_config
from research.controller import classify_route, parse_xml_tool_call, run_research_request
from research.experience import (
    EXPERIENCE_SCHEMA,
    DistilledExperienceLibrary,
    extract_gripper_transitions,
    infer_skill_family,
)
from research.pragmatics import SlotOracle, load_pragmatics_manifest
from research.xml_tools import (
    XmlProtocolFormatter,
    XmlQueryBackend,
    feedback_xml,
    load_eta0_1204_system_prompt,
    parse_executor_xml_message,
    parse_xml_action,
    write_xml_observation,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_MANIFEST = REPO_ROOT / "research/manifests/pilot_libero20_v1.json"
CONFIGS_DIR = REPO_ROOT / "research/configs"


def _dummy_observation(step: int) -> Observation:
    obs = TwoStageRobot().observe()
    obs_id = f"obs-{step:03d}"
    obs.wrist_camera.observation_id = obs_id
    obs.robot.observation_id = obs_id
    obs.state = {
        "eef_pose_base": {
            "position_mm": [100.0, 0.0, 200.0],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        },
        "gripper_open_width_mm": 40.0,
    }
    return obs


class MockPhysicalAdapter:
    """Simulates a stateful robot environment whose physical state persists across sessions."""

    def __init__(self, *, succeed_on_action: int | None = None, fail_execution_until: int = 0):
        self.step = 0
        self.actions_executed = 0
        self.succeed_on_action = succeed_on_action
        self.fail_execution_until = fail_execution_until
        self.meta = {"initial_state_sha256": "deadbeef" * 8, "task_name": "mock_task"}
        self.completion = {
            "status": "checked",
            "feedback": {
                "conditions": [{"requirement_id": "req_1", "satisfied_in_last_evaluation": False}]
            },
        }
        self._succeeded = False

    def observe(self) -> Observation:
        return _dummy_observation(self.step)

    def validate_action(self, action: dict, observation: Observation) -> None:
        if action.get("stage") != "move_to":
            raise ValueError("only move_to supported in mock")

    def execute(self, action: dict) -> dict:
        self.actions_executed += 1
        self.step += 1
        if self.succeed_on_action is not None and self.actions_executed >= self.succeed_on_action:
            self._succeeded = True
            self.completion["feedback"]["conditions"][0]["satisfied_in_last_evaluation"] = True
            return {"termination": "path_complete", "executed_ticks": 10}
        if self.actions_executed <= self.fail_execution_until:
            return {
                "termination": "tracking_lag_reobserve",
                "executed_ticks": 4,
                "interrupted": True,
            }
        return {"termination": "path_complete", "executed_ticks": 10}

    def success(self) -> bool:
        return self._succeeded


def _chat_reply(payload: dict) -> dict:
    return {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": json.dumps(payload, ensure_ascii=False)},
            }
        ],
        "usage": {"completion_tokens": 32},
    }


def _xml_reply(content: str) -> dict:
    return {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": content},
            }
        ],
        "usage": {"completion_tokens": 32},
    }


def test_xml_tool_call_parser_strictness_and_prose_tolerance():
    raw = (
        "Let me check the two visible bowls.\n"
        "<tool_call>\n"
        "<function=ask_clarification>\n"
        "<parameter=question>\n"
        'Do you mean the "black bowl" next to the ramekin?\n'
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
    )
    name, fields = parse_xml_tool_call(raw)
    assert name == "ask_clarification"
    assert fields == {"question": 'Do you mean the "black bowl" next to the ramekin?'}

    # Multiple tool calls must be rejected
    with pytest.raises(ValueError, match="exactly one"):
        parse_xml_tool_call(
            "<tool_call><function=a><parameter=x>1</parameter></function></tool_call>"
            "<tool_call><function=b><parameter=x>2</parameter></function></tool_call>"
        )

    # Duplicate child parameter tags must be rejected
    with pytest.raises(ValueError, match="duplicate"):
        parse_xml_tool_call(
            "<tool_call><function=a><parameter=x>1</parameter>"
            "<parameter=x>2</parameter></function></tool_call>"
        )

    # Stray text inside <function> must be rejected
    with pytest.raises(ValueError, match="unexpected"):
        parse_xml_tool_call(
            "<tool_call><function=a>stray<parameter=x>1</parameter></function></tool_call>"
        )


def test_eta0_1204_real_xml_action_examples_and_strict_rejections(tmp_path):
    # Real supervised XML examples verified from ETA0-preview-27B-1204 audit
    examples = {
        "mark_point": (
            "<action><stage>mark_point</stage><observation_id>ep250011-node17-frame936"
            "</observation_id><camera>wrist</camera><point_xy_px>312 276</point_xy_px></action>"
        ),
        "motion_traj": (
            "<action><stage>motion_traj</stage>"
            "<schema_version>interactive-keynodes-mm-rotvec-v1</schema_version>"
            "<observation_id>ep250011-node17-frame936</observation_id>"
            "<coordinate_frame>robot0_base</coordinate_frame>"
            "<control_hz>20</control_hz><horizon_ticks>60</horizon_ticks>"
            "<gripper_command>hold</gripper_command><knots>"
            "<knot><tick>0</tick><position_base_mm>646.8 122.1 149.6</position_base_mm>"
            "<rotation_vector_deg>0.0 179.6 0.1</rotation_vector_deg></knot>"
            "<knot><tick>59</tick><position_base_mm>608.0 80.0 3.0</position_base_mm>"
            "<rotation_vector_deg>0.0 179.6 0.1</rotation_vector_deg></knot>"
            "</knots></action>"
        ),
        "move_to": (
            "\n\n<action><stage>move_to</stage><observation_id>ep240043-node0-frame0"
            "</observation_id><delta_position_mm>110.6 36.5 -72.8</delta_position_mm>"
            "<delta_rotation_vector_deg>0.0 0.0 0.0</delta_rotation_vector_deg>"
            "<gripper_command>open</gripper_command><horizon_ticks>30</horizon_ticks></action>"
        ),
        "bbox": (
            "<action><stage>bbox</stage><observation_id>ep160031-node0-frame0</observation_id>"
            "<camera>external</camera><bbox_xyxy_px>354 291 403 347</bbox_xyxy_px></action>"
        ),
        "finish": (
            "<action><stage>finish</stage><observation_id>COPY_CURRENT</observation_id></action>"
        ),
    }

    mp = parse_xml_action(examples["mark_point"])
    assert mp == {
        "stage": "mark_point",
        "observation_id": "ep250011-node17-frame936",
        "camera": "wrist",
        "point_xy_px": [312, 276],
    }

    mt = parse_xml_action(examples["motion_traj"])
    assert mt["stage"] == "motion_traj"
    assert mt["control_hz"] == 20
    assert mt["horizon_ticks"] == 60
    assert len(mt["knots"]) == 2
    assert mt["knots"][0]["position_base_mm"] == [646.8, 122.1, 149.6]

    mv = parse_xml_action(examples["move_to"])
    assert mv["delta_position_mm"] == [110.6, 36.5, -72.8]
    assert mv["horizon_ticks"] == 30

    bb = parse_xml_action(examples["bbox"])
    assert bb["bbox_xyxy_px"] == [354, 291, 403, 347]

    fin = parse_xml_action(examples["finish"])
    assert fin == {"stage": "finish", "observation_id": "COPY_CURRENT"}

    # Verify audit artifact file directly when present in workspace
    audit_examples = REPO_ROOT / (
        "outputs/eta0-1204-schema-dflash-audit-20261204/training-action-examples.json"
    )
    if audit_examples.is_file():
        for raw in json.loads(audit_examples.read_text()).values():
            parsed = parse_xml_action(raw)
            assert parsed["stage"] in {"move_to", "motion_traj", "bbox", "mark_point", "finish"}

    # Strict rejections matching training-system-prompt.txt & anomaly scan
    for bad in (
        # Brackets / commas forbidden
        "<action><stage>mark_point</stage><observation_id>x</observation_id>"
        "<camera>wrist</camera><point_xy_px>[312, 276]</point_xy_px></action>",
        # Duplicate top-level tag (observed in 24 training anomalies)
        "<action><stage>mark_point</stage><observation_id>x</observation_id>"
        "<observation_id>x</observation_id><camera>wrist</camera>"
        "<point_xy_px>10 20</point_xy_px></action>",
        # Extra field (observed in training anomalies)
        "<action><stage>mark_point</stage><stage_extra>1</stage_extra>"
        "<observation_id>x</observation_id><camera>wrist</camera>"
        "<point_xy_px>10 20</point_xy_px></action>",
        # Markdown fence forbidden
        "```xml\n<action><stage>finish</stage><observation_id>x</observation_id></action>\n```",
        # Attributes forbidden
        '<action id="1"><stage>finish</stage><observation_id>x</observation_id></action>',
        # Float in integer pixel vector forbidden
        "<action><stage>mark_point</stage><observation_id>x</observation_id>"
        "<camera>wrist</camera><point_xy_px>312.5 276</point_xy_px></action>",
    ):
        with pytest.raises(ValueError):
            parse_xml_action(bad)

    # Verify bind_observation_examples binds XML <observation_id> from BOTH JSON & XML user obs
    sys_prompt = load_eta0_1204_system_prompt()
    assert "<observation_id>COPY_CURRENT</observation_id>" in sys_prompt
    for obs_text in (
        '{"observation_id":"obs-007"}',
        "<observation><observation_id>obs-007</observation_id></observation>",
    ):
        bound = bind_observation_examples(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": [{"type": "text", "text": obs_text}]},
            ]
        )
        assert "<observation_id>obs-007</observation_id>" in bound[0]["content"]
        assert "<observation_id>COPY_CURRENT</observation_id>" not in bound[0]["content"]
        assert "<observation_id>CURRENT</observation_id>" not in bound[0]["content"]

    # End-to-end harness.run using full ETA0-1204 XML observation, feedback, rejection & action
    adapter = MockPhysicalAdapter(succeed_on_action=2)
    seen_histories = []

    def xml_action_policy(messages):
        seen_histories.append(messages)
        obs_id = adapter.observe().robot.observation_id
        # Turn 1: send an invalid XML action to verify exact 1204 rejection text
        if len(seen_histories) == 1:
            return _xml_reply(
                "<action><stage>move_to</stage><observation_id>bad</observation_id></action>"
            )
        return _xml_reply(
            f"<action><stage>move_to</stage><observation_id>{obs_id}</observation_id>"
            "<delta_position_mm>10.0 0.0 0.0</delta_position_mm>"
            "<delta_rotation_vector_deg>0.0 0.0 0.0</delta_rotation_vector_deg>"
            "<gripper_command>open</gripper_command><horizon_ticks>15</horizon_ticks></action>"
        )

    res = run(
        adapter,
        xml_action_policy,
        instruction="test 1204 xml action",
        action_prompt=sys_prompt,
        output_dir=tmp_path / "xml_exec_1204",
        bind_observation_ids=True,
        progress_access="hidden",
        message_parser=parse_executor_xml_message,
        protocol_formatter=XmlProtocolFormatter(gripper_width_mm_fn=lambda: 61.9),
        observation_writer=write_xml_observation,
        query_backend=XmlQueryBackend,
    )
    assert res["success"] is True
    assert res["actions"] == 2
    assert res["rejections"] == 1
    first_call = seen_histories[0]
    assert '{"stage":"bbox"' not in first_call[0]["content"]
    assert "<observation_id>obs-000</observation_id>" in first_call[0]["content"]
    # Verify exact 1204 observation labels and <observation> XML structure
    obs_parts = first_call[1]["content"]
    assert obs_parts[0]["text"] == "external RGB"
    assert obs_parts[2]["text"] == "wrist RGB with measured robot-base XYZ and jaw overlay"
    obs_xml = obs_parts[4]["text"]
    assert obs_xml.startswith("<observation><observation_id>obs-000</observation_id>")
    assert '<position_mm type="list"><item>100.0</item>' in obs_xml
    assert "<rotation_vector_deg" in obs_xml
    assert '<previous_execution null="true" />' in obs_xml
    assert "<wrist_overlay_notice>" in obs_xml
    assert "<measured_state>" not in obs_xml

    # Verify exact 1204 rejection text & <feedback><execution> XML (including gripper width)
    third_call = seen_histories[2]
    rej_text = third_call[3]["content"][0]["text"]
    assert rej_text.startswith("Rejected without executing any action:")
    assert "move_to, motion_traj, bbox, mark_point or finish XML" in rej_text
    exec_text = third_call[5]["content"][0]["text"]
    assert exec_text.startswith("<feedback><execution>")
    assert "<termination>path_complete</termination>" in exec_text
    assert "<gripper_open_width_mm>61.9</gripper_open_width_mm>" in exec_text


def test_feedback_xml_matches_frozen_1204_serializer_rules():
    rendered = feedback_xml(
        {
            "geometry_valid": True,
            "segmented": False,
            "invalid_reason": None,
            "remaining_knots": [],
            "K_image_px": [[-333.6, 0.0, 255.5], [0.0, 333.6, 255.5], [0.0, 0.0, 1.0]],
        },
        root_name="feedback",
    )
    assert "<geometry_valid>true</geometry_valid>" in rendered
    assert "<segmented>false</segmented>" in rendered
    assert '<invalid_reason null="true" />' in rendered
    assert '<remaining_knots type="list" />' in rendered
    assert (
        '<K_image_px type="list"><item type="list"><item>-333.6</item>'
        "<item>0.0</item><item>255.5</item></item>"
    ) in rendered

    qf = XmlProtocolFormatter.format_query_feedback(
        {
            "stage": "mark_point",
            "observation_id": "obs-001",
            "point_xy_px": [94, 228],
            "geometry_valid": True,
            "invalid_reason": None,
            "instruction": (
                'Optional:\n{"stage":"mark_point","observation_id":"CURRENT",'
                '"camera":"wrist","point_xy_px":[u,v]}'
            ),
        },
        queries_used=1,
        max_queries=4,
    )
    assert qf["text"].startswith("<feedback><stage>mark_point</stage>")
    assert '<point_xy_px type="list"><item>94</item><item>228</item></point_xy_px>' in qf["text"]
    assert "<queries_used>1</queries_used><queries_remaining>3</queries_remaining>" in qf["text"]
    assert "&lt;action&gt;&lt;stage&gt;mark_point&lt;/stage&gt;" in qf["text"]


def test_pilot_manifest_integrity_and_zero_token_routing():
    manifest = load_pragmatics_manifest(PILOT_MANIFEST)
    assert len(manifest.cases) == 20
    assert len(manifest.by_category("ambiguous")) == 4
    assert len(manifest.by_category("unambiguous_control")) == 4
    assert len(manifest.by_category("recoverable_stall")) == 4
    assert len(manifest.by_category("regression_guard")) == 4

    for case in manifest.cases.values():
        route = classify_route(case.user_prompt, routing_mode="selective_fast_path")
        if case.category in {
            "ambiguous",
            "cross_lingual_zh",
            "cross_lingual_ja",
            "colloquial_indirect",
        }:
            assert route["route"] == "upper_prepare", (case.case_id, route)
        else:
            assert route["route"] == "direct_pass_through", (case.case_id, route)


def test_all_pilot_configs_load_cleanly():
    for name in (
        "arm0_base.json",
        "arm1_selective_prepare.json",
        "arm2a_rescue_hint_only.json",
        "arm2b_rescue_reset.json",
        "arm0_base_1204_xml.json",
        "arm1_selective_prepare_1204_xml.json",
        "arm2a_rescue_hint_only_1204_xml.json",
        "arm2b_rescue_reset_1204_xml.json",
    ):
        cfg = load_research_config(CONFIGS_DIR / name)
        assert cfg.schema_version == RESEARCH_CONFIG_SCHEMA
        assert len(cfg.config_sha256) == 64


def test_slot_oracle_zero_leakage_and_over_clarification():
    manifest = load_pragmatics_manifest(PILOT_MANIFEST)
    amb = manifest.get("amb-spatial-01")
    oracle = SlotOracle(amb)

    # Irrelevant question reveals nothing
    neutral = oracle.ask("Is the robot arm calibrated?")
    assert "ramekin" not in neutral.lower()
    assert not oracle.summary()["all_required_resolved"]

    # Shared-word off-subject question ("Which plate...?") must NOT leak the bowl slot
    off_subject = oracle.ask("Which plate should I use?")
    assert "ramekin" not in off_subject.lower()
    assert not oracle.summary()["all_required_resolved"]

    # Targeted question resolves missing slot
    ans = oracle.ask("Which black bowl do you want me to pick up?")
    assert "ramekin" in ans.lower()
    summary = oracle.summary()
    assert summary["all_required_resolved"] is True
    assert summary["over_clarification"] is False

    # Asking on unambiguous control logs over_clarification=True
    ctrl = manifest.get("ctrl-spatial-01")
    ctrl_oracle = SlotOracle(ctrl)
    ctrl_oracle.ask("Which bowl do you mean?")
    assert ctrl_oracle.summary()["over_clarification"] is True


def test_selective_fast_path_incurs_zero_upper_calls(tmp_path):
    adapter = MockPhysicalAdapter(succeed_on_action=1)
    upper_calls = []

    def fail_if_called(*args, **kwargs):
        upper_calls.append(1)
        raise AssertionError("upper should not be called on clear direct_pass_through")

    def execute_session(
        path, budget, rem_actions, rem_calls, obs, instruction, context, session_num, on_step
    ):
        def policy(messages):
            obs_id = adapter.observe().robot.observation_id
            return _chat_reply({"stage": "move_to", "observation_id": obs_id})

        return run(
            adapter,
            policy,
            instruction=instruction,
            action_prompt="Test prompt",
            output_dir=path,
            max_calls=rem_calls,
            max_actions=rem_actions,
            initial_observation=obs,
            attempt_context=context,
            budget=budget,
            progress_access="on_request",
            on_step_boundary=on_step,
        )

    cfg = load_research_config(CONFIGS_DIR / "arm1_selective_prepare.json")
    result = run_research_request(
        adapter,
        goal="pick up the butter and place it in the basket",
        output=tmp_path / "fast",
        execute_session=execute_session,
        config=cfg,
        chat=fail_if_called,
    )
    assert result["success"] is True
    assert result["route"]["route"] == "direct_pass_through"
    assert result["upper_calls"] == 0
    assert upper_calls == []


def test_ambiguous_clarification_end_to_end_with_oracle(tmp_path):
    manifest = load_pragmatics_manifest(PILOT_MANIFEST)
    case = manifest.get("amb-spatial-01")
    oracle = SlotOracle(case)
    adapter = MockPhysicalAdapter(succeed_on_action=1)
    upper_turns = []

    def mock_upper(messages, *, deadline, max_tokens):
        upper_turns.append(messages)
        if len(upper_turns) == 1:
            return _xml_reply(
                "<tool_call>\n<function=ask_clarification>\n"
                "<parameter=question>\n"
                "Which black bowl on the table should I pick up?\n"
                "</parameter>\n"
                "</function>\n</tool_call>"
            )
        return _xml_reply(
            "<tool_call>\n<function=handoff_task>\n"
            "<parameter=instruction>\n"
            "Pick up the black bowl next to the ramekin and place it on the plate.\n"
            "</parameter>\n</function>\n</tool_call>"
        )

    seen_instructions = []

    def execute_session(
        path, budget, rem_actions, rem_calls, obs, instruction, context, session_num, on_step
    ):
        seen_instructions.append(instruction)

        def policy(messages):
            obs_id = adapter.observe().robot.observation_id
            return _chat_reply({"stage": "move_to", "observation_id": obs_id})

        return run(
            adapter,
            policy,
            instruction=instruction,
            action_prompt="Test prompt",
            output_dir=path,
            max_calls=rem_calls,
            max_actions=rem_actions,
            initial_observation=obs,
            attempt_context=context,
            budget=budget,
            progress_access="on_request",
            on_step_boundary=on_step,
        )

    cfg = load_research_config(CONFIGS_DIR / "arm1_selective_prepare.json")
    result = run_research_request(
        adapter,
        goal=case.user_prompt,
        output=tmp_path / "amb",
        execute_session=execute_session,
        config=cfg,
        chat=mock_upper,
        ask=oracle.ask,
    )
    assert result["success"] is True
    assert result["clarification_turns"] == 1
    assert "ramekin" in seen_instructions[0].lower()
    assert oracle.summary()["all_required_resolved"] is True


@pytest.mark.parametrize("rescue_mode", ["detect_only", "hint_only", "hint_and_reset"])
def test_three_arm_stall_rescue_ablation_and_unified_budget(tmp_path, rescue_mode):
    # Actions 1-3 fail with tracking_lag_reobserve (triggers StallDetector consecutive_failures=3);
    # action 4 succeeds cleanly on the SAME physical adapter.
    adapter = MockPhysicalAdapter(succeed_on_action=4, fail_execution_until=3)
    observed_messages = []

    def mock_upper(messages, *, deadline, max_tokens):
        return _xml_reply(
            "<tool_call>\n<function=rescue_handoff>\n"
            "<parameter=diagnosis>\nRepeated tracking lag near handle.\n</parameter>\n"
            "<parameter=guidance>\n"
            "Re-align wrist vertically before grasping the target.\n"
            "</parameter>\n"
            "<parameter=uncertainty>\nExact contact force is not visible from RGB.\n</parameter>\n"
            "</function>\n</tool_call>"
        )

    def execute_session(
        path, budget, rem_actions, rem_calls, obs, instruction, context, session_num, on_step
    ):
        def policy(messages):
            observed_messages.append((session_num, messages))
            obs_id = adapter.observe().robot.observation_id
            return _chat_reply({"stage": "move_to", "observation_id": obs_id})

        return run(
            adapter,
            policy,
            instruction=instruction,
            action_prompt="Test prompt",
            output_dir=path,
            max_calls=rem_calls,
            max_actions=rem_actions,
            initial_observation=obs,
            attempt_context=context,
            budget=budget,
            progress_access="on_request",
            on_step_boundary=on_step,
        )

    cfg = ResearchConfig(
        arm_name=f"test_{rescue_mode}",
        routing_mode="always_direct",
        clarify=False,
        rewrite=False,
        rescue_mode=rescue_mode,
        max_rescues=1,
        stall_failures=3,
        total_max_actions=6,
        total_max_calls=20,
        max_sessions=3 if rescue_mode == "hint_and_reset" else 1,
    )
    result = run_research_request(
        adapter,
        goal="push the plate to the front of the stove",
        output=tmp_path / rescue_mode,
        execute_session=execute_session,
        config=cfg,
        chat=mock_upper,
    )
    assert result["success"] is True
    assert result["actions"] == 4
    assert len(result["stall_triggers"]) == 1
    assert result["stall_triggers"][0]["stall_reason"] == "consecutive_failures"

    if rescue_mode == "detect_only":
        assert result["upper_calls"] == 0
        assert result["session_count"] == 1
    elif rescue_mode == "hint_only":
        assert result["upper_calls"] == 1
        assert result["session_count"] == 1
        last_msg_text = json.dumps(observed_messages[-1][1][-1])
        assert "surgical_visual_rescue_hint_v2" in last_msg_text
    elif rescue_mode == "hint_and_reset":
        assert result["upper_calls"] == 1
        assert result["session_count"] == 2
        assert result["sessions"][0]["reason"] == "handoff"
        assert result["sessions"][1]["reason"] == "native_success"
        # Session 2 must carry the non-amnesic handoff packet and fresh short message history
        s2_msgs = [m for s, m in observed_messages if s == 2][0]
        assert len(s2_msgs) == 2  # system + fresh observation with handoff packet
        handoff_packet = json.loads(s2_msgs[-1]["content"][0]["text"])
        assert handoff_packet["kind"] == "non_amnesic_rescue_handoff_v2"
        assert handoff_packet["original_goal"] == "push the plate to the front of the stove"
        assert "camera_and_frame_notice" in handoff_packet
        # Under progress_access='on_request' without explicit query, completion must be None
        assert handoff_packet["latest_public_completion"] is None


def test_rescue_respects_on_request_completion_and_endpoint_call_budget(tmp_path):
    """Verify P1 #2 (no unqueried completion leak) and P1 #4 (compaction calls deducted)."""
    adapter = MockPhysicalAdapter(succeed_on_action=10, fail_execution_until=3)
    seen_upper_payloads = []
    seen_rem_calls = []
    endpoint_calls = {"n": 0}

    def mock_upper(messages, *, deadline, max_tokens):
        seen_upper_payloads.append(json.loads(messages[1]["content"][0]["text"]))
        return _xml_reply(
            "<tool_call>\n<function=rescue_handoff>\n"
            "<parameter=diagnosis>\nStalled near object.\n</parameter>\n"
            "<parameter=guidance>\nRe-approach from above.\n</parameter>\n"
            "<parameter=uncertainty>\nGrasp contact unverified.\n</parameter>\n"
            "</function>\n</tool_call>"
        )

    def execute_session(
        path, budget, rem_actions, rem_calls, obs, instruction, context, session_num, on_step
    ):
        seen_rem_calls.append(rem_calls)

        def policy(messages):
            # Simulate extra hidden compaction calls on the lower endpoint
            endpoint_calls["n"] += 2
            obs_id = adapter.observe().robot.observation_id
            return _chat_reply({"stage": "move_to", "observation_id": obs_id})

        return run(
            adapter,
            policy,
            instruction=instruction,
            action_prompt="Test prompt",
            output_dir=path,
            max_calls=rem_calls,
            max_actions=rem_actions,
            initial_observation=obs,
            attempt_context=context,
            budget=budget,
            progress_access="on_request",
            on_step_boundary=on_step,
        )

    cfg = ResearchConfig(
        arm_name="test_budget_and_privacy",
        routing_mode="always_direct",
        clarify=False,
        rewrite=False,
        rescue_mode="hint_and_reset",
        max_rescues=1,
        stall_failures=3,
        total_max_actions=10,
        total_max_calls=8,
        max_sessions=3,
    )
    res = run_research_request(
        adapter,
        goal="push the plate to the front of the stove",
        output=tmp_path / "privacy_budget",
        execute_session=execute_session,
        config=cfg,
        chat=mock_upper,
        lower_call_counter=lambda: endpoint_calls["n"],
        progress_access="on_request",
    )
    assert len(seen_upper_payloads) == 1
    assert seen_upper_payloads[0]["latest_public_completion"] is None
    # Session 1 ran 3 policy calls -> 6 endpoint calls -> session 2 must get only 8 - 6 = 2 calls!
    assert seen_rem_calls == [8, 2]
    assert res["reason"] == "call_budget"


def test_experience_v2_gripper_transitions_and_honesty_checks(tmp_path):
    records = [
        {
            "action": {"stage": "move_to"},
            "result": {
                "requested_final_pose": {"gripper_command": "open"},
                "executed_ticks": 10,
                "termination": "path_complete",
            },
        },
        {
            "action": {"stage": "move_to"},
            "result": {
                "requested_final_pose": {"gripper_command": "close"},
                "executed_ticks": 12,
                "termination": "path_complete",
            },
        },
        {
            "action": {"stage": "move_to"},
            "result": {
                "requested_final_pose": {"gripper_command": "close"},
                "executed_ticks": 15,
                "termination": "path_complete",
            },
        },
        {
            "action": {"stage": "move_to"},
            "result": {
                "requested_final_pose": {"gripper_command": "open"},
                "executed_ticks": 8,
                "termination": "path_complete",
            },
        },
    ]
    transitions = extract_gripper_transitions(records)
    assert [t["action_index"] for t in transitions] == [1, 3]
    assert (
        infer_skill_family("open the top drawer and put the bowl inside") == "articulated_container"
    )

    # Build a valid v2 experience library with 1 keyframe and verify anti-leakage + honesty
    img_path = tmp_path / "kf.jpg"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(img_path)
    img_sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
    lib_path = tmp_path / "exp_v2.json"
    card = {
        "id": "card-drawer-01",
        "task_name": "open_top_drawer_put_bowl",
        "skill_family": "articulated_container",
        "goal": "open the top drawer and put the bowl inside",
        "initial_state_sha256": "aaaa" * 16,
        "outcome": "native_success",
        "observed_preconditions": ["pull handle fully open before placing"],
        "stage_rhythm": ["approach_handle", "close_and_pull", "open_and_place"],
        "gripper_transitions": transitions,
        "keyframe": {"file": "kf.jpg", "sha256": img_sha, "before_action": 2},
    }
    lib_path.write_text(
        json.dumps(
            {
                "schema_version": EXPERIENCE_SCHEMA,
                "protocol": "libero-osc-two-view-v1",
                "cards": [card],
            }
        )
    )
    lib = DistilledExperienceLibrary(lib_path)
    assert len(lib.candidates("open drawer", exclude_task_names={"open_top_drawer_put_bowl"})) == 0
    assert len(lib.candidates("open drawer", exclude_families={"articulated_container"})) == 0
    assert len(lib.render("card-drawer-01", mode="text_only")) == 1
    assert len(lib.render("card-drawer-01", mode="one_keyframe")) == 3

    # Fabricated failure_traps without failure_sources must be rejected
    bad_card = dict(card, failure_traps=["do not drop bowl"])
    bad_path = tmp_path / "bad_exp.json"
    bad_path.write_text(
        json.dumps(
            {
                "schema_version": EXPERIENCE_SCHEMA,
                "protocol": "libero-osc-two-view-v1",
                "cards": [bad_card],
            }
        )
    )
    with pytest.raises(ValueError, match="failure_sources"):
        DistilledExperienceLibrary(bad_path)


def test_pose_only_stall_detector_when_completion_hidden():
    """When progress_access='hidden' (completion=None), pose-only stall detection must fire."""
    from eta0.executor_led import StallDetector

    def _state(x: float, y: float = 0.0, z: float = 200.0, width: float = 80.0):
        return {
            "eef_pose_base": {
                "position_mm": [x, y, z],
                "rotation_vector_deg": [0.0, 0.0, 0.0],
            },
            "gripper_open_width_mm": width,
        }

    ok_fb = {"termination": "path_complete", "executed_ticks": 10}

    # 1. Healthy moving trajectory -> 0 false positives under allow_pose_only_stall=True.
    healthy = StallDetector(plateau=4, allow_pose_only_stall=True, stagnation_window=6)
    for step in range(20):
        assert healthy.observe("execution", ok_fb, None, _state(step * 25.0)) is None

    # 2. Spatial stagnation (6 moves inside <=15mm & <=4mm gripper) -> fires once, then resets.
    stag = StallDetector(plateau=4, allow_pose_only_stall=True, stagnation_window=6)
    for step in range(5):
        assert stag.observe("execution", ok_fb, None, _state(100.0 + (step % 2) * 3.0)) is None
    assert stag.observe("execution", ok_fb, None, _state(102.0)) == "spatial_stagnation"
    # Cooldown: next step must NOT immediately re-fire.
    assert stag.observe("execution", ok_fb, None, _state(102.0)) is None

    # 3. Pose revisit loop (oscillating >15mm so stagnation doesn't fire, returning to same pose).
    loop = StallDetector(plateau=3, allow_pose_only_stall=True, stagnation_window=6)
    cycle = [0.0, 60.0, 120.0]
    triggers = []
    for step in range(10):
        res = loop.observe("execution", ok_fb, None, _state(cycle[step % 3]))
        if res is not None:
            triggers.append((step, res))
    assert any(reason == "pose_revisit_loop" for _, reason in triggers)

    # 4. Legacy default (allow_pose_only_stall=False) remains silent when completion is None.
    legacy = StallDetector(plateau=4, allow_pose_only_stall=False)
    for _ in range(12):
        assert legacy.observe("execution", ok_fb, None, _state(100.0)) is None


@pytest.mark.parametrize("rescue_mode", ["hint_only", "hint_and_reset"])
def test_xml_hidden_progress_spatial_stagnation_triggers_rescue(tmp_path, rescue_mode):
    """End-to-end: xml_action + progress_access='hidden' triggers rescue on spatial stagnation."""
    adapter = MockPhysicalAdapter(succeed_on_action=7, fail_execution_until=0)
    upper_calls = []

    def mock_upper(messages, *, deadline, max_tokens):
        upper_calls.append(messages)
        return _xml_reply(
            "<tool_call>\n<function=rescue_handoff>\n"
            "<parameter=diagnosis>\nArm is hovering near the bowl.\n</parameter>\n"
            "<parameter=guidance>\nDescend vertically to grasp the bowl rim.\n</parameter>\n"
            "<parameter=uncertainty>\nContact depth unverified from RGB.\n</parameter>\n"
            "</function>\n</tool_call>"
        )

    def execute_session(
        path, budget, rem_actions, rem_calls, obs, instruction, context, session_num, on_step
    ):
        def policy(messages):
            obs_id = adapter.observe().robot.observation_id
            return _chat_reply({"stage": "move_to", "observation_id": obs_id})

        return run(
            adapter,
            policy,
            instruction=instruction,
            action_prompt="Test prompt",
            output_dir=path,
            max_calls=rem_calls,
            max_actions=rem_actions,
            initial_observation=obs,
            attempt_context=context,
            budget=budget,
            progress_access="hidden",
            on_step_boundary=on_step,
        )

    cfg = ResearchConfig(
        arm_name=f"xml_hidden_{rescue_mode}",
        routing_mode="always_direct",
        executor_protocol="xml_action",
        clarify=False,
        rewrite=False,
        rescue_mode=rescue_mode,
        max_rescues=1,
        stall_failures=3,
        stall_plateau=8,
        total_max_actions=10,
        total_max_calls=30,
        max_sessions=3 if rescue_mode == "hint_and_reset" else 1,
    )
    result = run_research_request(
        adapter,
        goal="pick up the black bowl next to the ramekin and place it on the plate",
        output=tmp_path / f"hidden_{rescue_mode}",
        execute_session=execute_session,
        config=cfg,
        chat=mock_upper,
        progress_access="hidden",
    )
    assert result["success"] is True
    assert result["rescues_used"] == 1
    assert len(upper_calls) == 1
    assert result["stall_triggers"][0]["stall_reason"] == "spatial_stagnation"
    if rescue_mode == "hint_and_reset":
        assert result["session_count"] == 2
    else:
        assert result["session_count"] == 1


def test_pragmatic_prompts_enforce_minimal_rewrite_permutation_and_anti_mirror():
    from research.controller import PRAGMATIC_BRIEF_JSON, PRAGMATIC_BRIEF_XML

    for brief in (PRAGMATIC_BRIEF_JSON, PRAGMATIC_BRIEF_XML):
        assert "8-18 words" in brief
        assert "Camera image left/right may be reversed" in brief
        assert "Never invent image left/right" in brief
        assert "ambiguous pairing" in brief
        assert "Multiple parts of a single fixture" in brief


def test_heartbeat_stall_detector_and_e2e_wide_loop_rescue(tmp_path):
    """P0.2: gated periodic_progress_heartbeat catches wide-loop wandering when completion=None."""
    from eta0.executor_led import StallDetector

    def _moving_state(step: int):
        # Moves 60mm every step so spatial_stagnation and pose_revisit_loop never trigger.
        return {
            "eef_pose_base": {
                "position_mm": [step * 60.0, 0.0, 200.0],
                "rotation_vector_deg": [0.0, 0.0, 0.0],
            },
            "gripper_open_width_mm": 80.0,
        }

    ok_fb = {"termination": "path_complete", "executed_ticks": 10}

    # 1. Default heartbeat_interval=0 remains silent.
    default_det = StallDetector(allow_pose_only_stall=True)
    for step in range(40):
        assert default_det.observe("execution", ok_fb, None, _moving_state(step)) is None

    # 2. heartbeat_interval=5 fires at step 5 and step 10 (0 false positives on steps 1..4).
    hb = StallDetector(allow_pose_only_stall=True, heartbeat_interval=5)
    hits = [hb.observe("execution", ok_fb, None, _moving_state(s)) for s in range(1, 11)]
    assert hits == [
        None,
        None,
        None,
        None,
        "periodic_progress_heartbeat",
        None,
        None,
        None,
        None,
        "periodic_progress_heartbeat",
    ]

    # 3. Does NOT fire when native completion conditions are visible (current is not None).
    known_completion = {
        "status": "checked",
        "feedback": {
            "conditions": [{"requirement_id": "req_1", "satisfied_in_last_evaluation": False}]
        },
    }
    hb_visible = StallDetector(allow_pose_only_stall=False, heartbeat_interval=4)
    for step in range(10):
        assert hb_visible.observe("execution", ok_fb, known_completion, _moving_state(step)) is None

    # 4. Resets heartbeat counter if another stall fires first.
    hb_reset = StallDetector(failures=2, allow_pose_only_stall=True, heartbeat_interval=4)
    fail_fb = {"termination": "tracking_lag_reobserve", "executed_ticks": 2, "interrupted": True}
    assert hb_reset.observe("execution", ok_fb, None, _moving_state(1)) is None
    assert hb_reset.observe("execution", fail_fb, None, _moving_state(2)) is None
    assert hb_reset.observe("execution", fail_fb, None, _moving_state(3)) == "consecutive_failures"
    # Counter reset -> next 3 normal steps must NOT fire heartbeat yet; 4th fires.
    assert hb_reset.observe("execution", ok_fb, None, _moving_state(4)) is None
    assert hb_reset.observe("execution", ok_fb, None, _moving_state(5)) is None
    assert hb_reset.observe("execution", ok_fb, None, _moving_state(6)) is None
    hb_hit = hb_reset.observe("execution", ok_fb, None, _moving_state(7))
    assert hb_hit == "periodic_progress_heartbeat"

    # 5. Config validation + 1204 XML arm2 configs carry heartbeat_interval=26.
    with pytest.raises(ValueError, match="stall_heartbeat_interval"):
        ResearchConfig(stall_heartbeat_interval=-1)
    cfg_2b = load_research_config(CONFIGS_DIR / "arm2b_rescue_reset_1204_xml.json")
    cfg_2a = load_research_config(CONFIGS_DIR / "arm2a_rescue_hint_only_1204_xml.json")
    assert cfg_2b.stall_heartbeat_interval == 26
    assert cfg_2a.stall_heartbeat_interval == 26

    # 6. End-to-end wide-loop wandering triggers periodic_progress_heartbeat rescue.
    class MovingMockAdapter(MockPhysicalAdapter):
        def observe(self) -> Observation:
            obs = _dummy_observation(self.step)
            obs.state["eef_pose_base"]["position_mm"] = [self.step * 60.0, 0.0, 200.0]
            return obs

    adapter = MovingMockAdapter(succeed_on_action=7)
    upper_calls = []

    def mock_upper(messages, *, deadline, max_tokens):
        upper_calls.append(messages)
        return _xml_reply(
            "<tool_call>\n<function=rescue_handoff>\n"
            "<parameter=diagnosis>\nArm is wandering across the table.\n</parameter>\n"
            "<parameter=guidance>\nReturn directly to the second moka pot.\n</parameter>\n"
            "<parameter=uncertainty>\nGrasp state unverified from RGB.\n</parameter>\n"
            "</function>\n</tool_call>"
        )

    def execute_session(
        path, budget, rem_actions, rem_calls, obs, instruction, context, session_num, on_step
    ):
        def policy(messages):
            obs_id = adapter.observe().robot.observation_id
            return _chat_reply({"stage": "move_to", "observation_id": obs_id})

        return run(
            adapter,
            policy,
            instruction=instruction,
            action_prompt="Test prompt",
            output_dir=path,
            max_calls=rem_calls,
            max_actions=rem_actions,
            initial_observation=obs,
            attempt_context=context,
            budget=budget,
            progress_access="hidden",
            on_step_boundary=on_step,
        )

    cfg = ResearchConfig(
        arm_name="xml_heartbeat_reset",
        routing_mode="always_direct",
        executor_protocol="xml_action",
        clarify=False,
        rewrite=False,
        rescue_mode="hint_and_reset",
        max_rescues=1,
        stall_heartbeat_interval=5,
        total_max_actions=10,
        total_max_calls=30,
        max_sessions=3,
    )
    result = run_research_request(
        adapter,
        goal="put both moka pots on the stove",
        output=tmp_path / "heartbeat_reset",
        execute_session=execute_session,
        config=cfg,
        chat=mock_upper,
        progress_access="hidden",
    )
    assert result["success"] is True
    assert result["rescues_used"] == 1
    assert len(upper_calls) == 1
    assert result["stall_triggers"][0]["stall_reason"] == "periodic_progress_heartbeat"
    assert result["session_count"] == 2


def test_p1_libero_pragmatics_v2_48_manifest_integrity_pairing_and_routing():
    v1 = load_pragmatics_manifest(PILOT_MANIFEST)
    v2 = load_pragmatics_manifest(REPO_ROOT / "research/manifests/libero_pragmatics_v2_48.json")
    assert len(v2.cases) == 48
    # Strictly supersets all 20 pilot cases.
    assert set(v1.cases).issubset(set(v2.cases))

    amb = v2.by_category("ambiguous")
    ctrl = v2.by_category("unambiguous_control")
    assert len(amb) == 12
    assert len(ctrl) == 12
    # Every amb-* case has a matched ctrl-* case on identical (suite, task_id, initial_index).
    for a in amb:
        ctrl_id = a.case_id.replace("amb-", "ctrl-", 1)
        c = v2.get(ctrl_id)
        assert (a.suite, a.task_id, a.initial_index) == (c.suite, c.task_id, c.initial_index)
        assert a.canonical_english == c.canonical_english
        # Verify SlotOracle resolves on natural disambiguating question without leaking.
        oracle = SlotOracle(a)
        probe = (
            "Which mug goes on which plate?"
            if "mug" in a.user_prompt.lower()
            else "Which drawer of the cabinet should I open?"
            if "drawer" in a.user_prompt.lower()
            else "Which compartment of the caddy should I use?"
            if "compartment" in a.user_prompt.lower()
            else "Which black bowl do you mean?"
        )
        oracle.ask(probe)
        assert oracle.summary()["all_required_resolved"] is True
        assert oracle.summary()["over_clarification"] is False

    # Routing split: 22 upper_prepare (12 amb + 10 xling/colloq) and 26 direct_pass_through.
    upper_cats = {"ambiguous", "cross_lingual_zh", "cross_lingual_ja", "colloquial_indirect"}
    for case in v2.cases.values():
        route = classify_route(case.user_prompt)
        if case.category in upper_cats:
            assert route["route"] == "upper_prepare", (case.case_id, route)
        else:
            assert route["route"] == "direct_pass_through", (case.case_id, route)




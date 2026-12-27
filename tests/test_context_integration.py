import copy
import json

import pytest
from test_harness import Robot, response

from eta0.harness import run, text
from eta0.rollout_context import MEMORY_NOTICE, CompactionError, HistoryCompactor
from eta0.run import estimate_tokens


def test_compact_recovers_one_observation_without_old_cot_and_keeps_audit(tmp_path):
    seen, summaries, events = [], [], []

    def summarize(messages, attempt, schema):
        summaries.append(messages)
        assert schema is None
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": "An incomplete reply executed nothing; continue from frame-0."
                    },
                }
            ]
        }

    def count_fixture_tokens(messages):
        # Test-only counter: don't treat base64 image bytes as text tokens.
        wire = copy.deepcopy(messages)
        for message in wire:
            if isinstance(message.get("content"), list):
                for part in message["content"]:
                    if part.get("type") == "image_url":
                        part["image_url"]["url"] = "fixture-image"
        return len(json.dumps(wire))

    compact = HistoryCompactor(
        task="test",
        count_tokens=count_fixture_tokens,
        summarize=summarize,
        record=events.append,
        threshold=8000,
        max_model_len=50000,
        max_output_tokens=128,
    )

    def policy(messages):
        seen.append(messages)
        result = response(finish="length" if len(seen) == 1 else "stop")
        result["choices"][0]["message"]["reasoning_content"] = (
            "OLD_COT_" + "x" * 15000 if len(seen) == 1 else "fresh thought"
        )
        return result

    result = run(
        Robot(),
        policy,
        instruction="test",
        action_prompt="move",
        output_dir=tmp_path / "run",
        context_compactor=compact,
    )
    assert result["success"] and result["actions"] == 1
    assert compact.compactions == 1
    assert "OLD_COT_" in json.dumps(summaries[0])
    assert "OLD_COT_" not in json.dumps(seen[1])
    assert "OLD_COT_" in (tmp_path / "run/events.jsonl").read_text()
    assert events[-1]["retained_assistant_reasoning_chars"] == 0


@pytest.mark.parametrize("layout", ["prefix_stable", "stage_compact"])
@pytest.mark.parametrize("with_context", [False, True])
@pytest.mark.parametrize("with_image", [False, True])
def test_compaction_keeps_frozen_request_before_memory(tmp_path, layout, with_context, with_image):
    seen, events = [], []
    context = [
        text({"grounded_instruction": "Pick up the silver can."}),
        text({"kind": "read_only_skill_guidance", "skill_id": "pick-place"}),
        text({"historical_success_example": "Pick up a can."}),
        text("Historical external frame before action 1"),
        {"type": "image_url", "image_url": {"url": "demo-image"}},
    ]

    def policy(messages):
        seen.append(messages)
        result = response(oid=f"frame-{len(seen) - 1}")
        if len(seen) == 1:
            result["choices"][0]["message"]["reasoning_content"] = "x" * 20000
        return result

    compact = HistoryCompactor(
        task="test",
        count_tokens=estimate_tokens,
        summarize=lambda *_: {
            "choices": [{"finish_reason": "stop", "message": {"content": "One move recorded."}}]
        },
        record=events.append,
        threshold=10000,
        max_model_len=30000,
        max_output_tokens=1024,
    )
    run(
        Robot(target=3),
        policy,
        instruction="test",
        action_prompt="move",
        output_dir=tmp_path / "run",
        context_layout=layout,
        stage_stride=2,
        context_compactor=compact,
        attempt_context=context if with_context else (),
        include_init_image=with_image,
    )
    assert len(seen) == 3
    assert compact.compactions == 1
    assert events[0]["after_tokens"] == estimate_tokens(seen[1]) < compact.threshold
    prefix_len = 2 if with_context or with_image else 1
    if with_context:
        assert seen[0][1]["content"][: len(context)] == context
    if with_image:
        initial_image = seen[0][1]["content"][-1]
        assert initial_image["type"] == "image_url"
        assert initial_image in seen[0][prefix_len]["content"]
    assert "x" * 20000 in (tmp_path / "run/events.jsonl").read_text()
    for wire in seen[1:]:
        assert wire[:prefix_len] == seen[0][:prefix_len]
        assert wire.count(seen[0][prefix_len - 1]) == 1
    assert seen[1][prefix_len]["content"][0]["text"].startswith(MEMORY_NOTICE)
    # A stage rollover clears the old memory but keeps the same task and examples.
    last_note = seen[2][prefix_len]["content"][0]["text"]
    assert last_note.startswith(MEMORY_NOTICE) == (layout == "prefix_stable")


@pytest.mark.parametrize("layout", ["prefix_stable", "stage_compact"])
@pytest.mark.parametrize("hint", [None, "Please continue."])
def test_bound_rejections_keep_last_repair_and_frozen_prefix(tmp_path, layout, hint):
    seen = []

    def policy(messages):
        seen.append(messages)
        if len(seen) > 3:
            return response()
        result = response(finish="length")
        result["choices"][0]["message"]["content"] = f"partial-{len(seen)} " + "x" * 4000
        return result

    compact = HistoryCompactor(
        task="test",
        count_tokens=estimate_tokens,
        summarize=lambda *_: {
            "choices": [{"finish_reason": "stop", "message": {"content": "No motion."}}]
        },
        threshold=6800,
        max_model_len=30000,
        max_output_tokens=1024,
    )
    result = run(
        Robot(),
        policy,
        instruction="test",
        action_prompt="move",
        output_dir=tmp_path / "run",
        context_compactor=compact,
        context_layout=layout,
        attempt_context=[text({"grounded_instruction": "Move once."})],
        bind_observation_ids=True,
        on_step_boundary=lambda **_: dict(action="inject_hint", hint=hint),
    )
    assert result["success"] and result["rejections"] == 3 and result["actions"] == 1
    assert compact.compactions == 2 and seen[-1][:2] == seen[0][:2]
    assert "partial-1" not in json.dumps(seen[-1])
    assert "partial-3" in seen[-1][-2]["content"]
    feedback = seen[-1][-1]["content"]
    assert "frame-0" in feedback[1]["text"]
    if hint:
        assert hint in feedback[-1]["text"]
    assert "partial-1" in (tmp_path / "run/events.jsonl").read_text()


def test_finish_feedback_does_not_stop_or_execute_physics(tmp_path):
    robot, seen = Robot(), []

    def policy(messages):
        seen.append(messages)
        return response(stage="finish" if len(seen) == 1 else "move")

    result = run(
        robot,
        policy,
        instruction="test",
        action_prompt="move",
        output_dir=tmp_path / "run",
        native_finish_feedback=True,
    )
    assert result["success"] and result["calls"] == 2 and robot.steps == 1
    feedback = json.loads(seen[1][-1]["content"][0]["text"])
    assert feedback["native_success"] is False and feedback["executed_ticks"] == 0


def test_observation_examples_bind_to_actual_id_without_rewriting_response(tmp_path):
    seen = []

    def policy(messages):
        seen.append(messages)
        return response(oid="CURRENT")

    result = run(
        Robot(),
        policy,
        instruction="test",
        action_prompt='Example: {"observation_id":"CURRENT"}',
        output_dir=tmp_path / "run",
        bind_observation_ids=True,
        max_calls=1,
    )
    assert '"observation_id":"frame-0"' in seen[0][0]["content"]
    assert result["actions"] == 0 and result["rejections"] == 1


def test_failed_compact_never_executes_a_physical_action(tmp_path):
    robot = Robot()
    compact = HistoryCompactor(
        task="test",
        count_tokens=lambda m: 9000,
        summarize=lambda *args: {
            "choices": [{"finish_reason": "stop", "message": {"content": ""}}]
        },
        threshold=8000,
        max_model_len=50000,
        max_output_tokens=128,
    )
    with pytest.raises(CompactionError):
        run(
            robot,
            lambda m: response(),
            instruction="test",
            action_prompt="move",
            output_dir=tmp_path / "run",
            context_compactor=compact,
        )
    assert robot.steps == 0 and compact.compactions == 0
    assert '"event": "infrastructure_error"' in (tmp_path / "run/events.jsonl").read_text()

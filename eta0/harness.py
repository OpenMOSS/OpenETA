"""One robot, one episode: observe -> policy -> validate -> execute -> observe.

The policy is injected (e.g. an existing Kimi client). Physical action semantics,
reset and native success belong to the benchmark adapter. No automatic physical
retry, controller, planner, parallel scheduler, or simulator dependency lives here.
"""

from __future__ import annotations

import base64
import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from PIL import Image

from eta0.prefix_context import CONTEXT_LAYOUTS, FourBlockContextSerializer
from eta0.rollout_context import bind_observation_examples
from eta0.tcp_overlay import CameraCalibration, RobotGeometry, render_tcp_overlay
from eta0.visual_query import QUERY_NOTICE, QUERY_STAGES, query


@dataclass
class Observation:
    external_rgb: Image.Image
    wrist_rgb: Image.Image
    wrist_camera: CameraCalibration
    robot: RobotGeometry
    state: dict  # Measured orientation, gripper width, previous execution, etc.
    query_views: dict = field(default_factory=dict)  # Optional synchronized QueryView per camera.


class Benchmark(Protocol):
    """Adapters may expose a cached `completion` receipt for the current physical state.

    Use a pending receipt before native evidence exists and None (or omit the
    attribute) to disable the tool. Reading a receipt must not step the simulator.
    """

    def observe(self) -> Observation: ...
    def validate_action(self, action: dict, observation: Observation) -> None:
        """Reject with ValueError before any physics; verify schema, units and bounds."""
        ...

    def execute(self, action: dict) -> dict:
        """Execute exactly once and return measured feedback; do not retry on failure."""
        ...

    def success(self) -> bool:
        """Original benchmark success, not a model prediction."""
        ...


def text(value):
    return {"type": "text", "text": value if isinstance(value, str) else json.dumps(value)}


def image_part(path):
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}


def parse_action(content):
    content = content.strip()
    if content.startswith("```") and content.endswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0]
    action = json.loads(content)
    if not isinstance(action, dict):
        raise ValueError("one JSON object required")
    return action


def write_observation(observation, folder, instruction):
    """Archive the default external/wrist input and construct its policy message."""
    overlay, metadata = render_tcp_overlay(
        observation.wrist_rgb, observation.wrist_camera, observation.robot
    )
    external_path, wrist_path = folder / "external.png", folder / "wrist_overlay.png"
    observation.external_rgb.save(external_path)
    observation.wrist_rgb.save(folder / "wrist_raw.png")
    overlay.save(wrist_path)
    (folder / "overlay.json").write_text(json.dumps(metadata, indent=2) + "\n")
    context = dict(
        task=instruction,
        observation_id=observation.robot.observation_id,
        reference_frame=observation.robot.reference_frame,
        measured_state=observation.state,
        overlay_notice=metadata["notice"],
    )
    message = {
        "role": "user",
        "content": [
            text("External RGB"),
            image_part(external_path),
            text("Wrist RGB with measured TCP overlay"),
            image_part(wrist_path),
            text(context),
        ],
    }
    return context, message


def run(
    benchmark: Benchmark,
    policy,
    *,
    instruction,
    action_prompt,
    output_dir,
    max_calls=120,
    max_actions=40,
    keep_observations=8,
    max_queries_per_observation=4,
    context_compactor=None,
    bind_observation_ids=False,
    native_finish_feedback=False,
    hierarchy=None,
    wall_time_s=None,
    budget=None,
    progress_access="default",
    initial_observation=None,
    attempt_context=(),
    on_observation=None,
    should_stop=None,
    on_step_boundary=None,
    message_parser=None,
    protocol_formatter=None,
    observation_writer=write_observation,
    query_backend=None,
    context_layout="legacy",
    stage_stride=6,
    include_init_image=False,
    stride_policy=None,
):
    """Policy(messages) returns a complete chat-completions response.

    Caller resets the benchmark and closes it afterwards. Use a fresh output
    directory; never silently resume an episode and repeat an uncertain action.
    Policy must enforce its own request timeout. This deliberately small loop
    has call/action bounds, not the original batch's wall-time/tick/memory guards.
    Optional context_compactor changes inference history only, never the audit.
    With a static user message, prepare must accept prefix_len and preserve
    that many leading messages when rebuilding and counting the request.
    In native_finish_feedback mode a premature model finish receives measured
    failure feedback and continues within the same call/action budgets.
    """
    if any(
        type(n) is not int or n <= 0
        for n in (max_calls, max_actions, keep_observations, max_queries_per_observation)
    ):
        raise ValueError("budgets must be positive integers")
    if context_compactor is not None and context_compactor.task != instruction:
        raise ValueError("compactor task must match the original instruction")
    if hierarchy is not None and hierarchy.calls:
        raise ValueError("create a fresh hierarchy per episode")
    if wall_time_s is not None and wall_time_s <= 0:
        raise ValueError("wall_time_s must be positive")
    if context_layout not in CONTEXT_LAYOUTS:
        raise ValueError(f"unsupported context_layout: {context_layout}")
    if type(stage_stride) is not int or stage_stride < 1:
        raise ValueError("stage_stride must be a positive integer")
    if stride_policy is not None:
        if context_layout != "stage_compact":
            raise ValueError("stride_policy requires stage_compact")
        if not callable(stride_policy):
            raise ValueError("stride_policy must be callable")
    serializer = (
        FourBlockContextSerializer(
            task=instruction,
            layout=context_layout,
            stage_stride=stage_stride,
            stride_policy=stride_policy,
            include_init_image=include_init_image,
            xml_mode=protocol_formatter is not None,
        )
        if context_layout != "legacy"
        else None
    )
    deadline = time.monotonic() + wall_time_s if wall_time_s is not None else float("inf")

    def out_of_time():
        if budget:
            return budget.clock() >= budget.lower_deadline()
        return time.monotonic() >= deadline

    transition = trigger = boundary_kind = None
    executing = False
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    query_notice = QUERY_NOTICE if query_backend is None else query_backend.QUERY_NOTICE
    query_stages = QUERY_STAGES if query_backend is None else query_backend.QUERY_STAGES
    run_query = query if query_backend is None else query_backend.query
    system_prompt = action_prompt + ("\n" + query_notice if query_notice else "")
    messages = [{"role": "system", "content": system_prompt}]
    if progress_access not in {"default", "on_request", "hidden"}:
        raise ValueError("unknown progress access mode")
    query_available = (
        progress_access != "hidden" and getattr(benchmark, "completion", None) is not None
    )
    if query_available:
        messages[0]["content"] += (
            "\nOptional task progress tool: to see which goal conditions the environment "
            "last observed as satisfied, send "
            '{"stage":"check_task_completion","observation_id":"CURRENT"}. '
            "Pending or null means unknown. Choose your next action from the current "
            "observation. Reading the same observation returns the same evidence, advances "
            "zero ticks, and shares the visual query limit."
        )
    calls = actions = rejected = queries = completion_queries = local_queries = 0
    last_queried_completion = None
    observation_messages = []
    observation = None

    def event(kind, **data):
        with (out / "events.jsonl").open("a") as stream:
            stream.write(
                json.dumps({"event": kind, "time_unix": time.time(), **data}, allow_nan=False)
                + "\n"
            )

    def finish(reason, detail=None):
        result = dict(
            reason=reason,
            success=bool(benchmark.success()),
            calls=calls,
            actions=actions,
            rejections=rejected,
            queries=queries,
            completion_queries=completion_queries,
        )
        if hierarchy is not None:
            result["upper_calls"] = hierarchy.calls
        if serializer is not None:
            result["context_layout"] = context_layout
            result["stage_stride"] = None if context_layout == "prefix_stable" else stage_stride
            result["stage_rollovers"] = serializer.rollovers
            if stride_policy is not None:
                result["initial_stage_stride"] = result.pop("stage_stride")
                result["dynamic_stride"] = True
        if budget:
            result.update(budget.metrics())
        if detail:
            result["detail"] = detail
        (out / "RESULT.json").write_text(json.dumps(result, indent=2) + "\n")
        return result

    try:
        while True:
            if benchmark.success():
                if hierarchy is not None and actions and observation is None:
                    final = benchmark.observe()
                    terminal = out / "terminal"
                    terminal.mkdir()
                    final.external_rgb.save(terminal / "external.png")
                    final.wrist_rgb.save(terminal / "wrist_raw.png")
                    event(
                        "terminal_observation",
                        folder="terminal",
                        observation_id=final.robot.observation_id,
                        measured_state=final.state,
                    )
                return finish("native_success")
            if out_of_time():
                return finish("wall_time_budget")
            if should_stop is not None and should_stop():
                return finish("user_stopped")
            if calls >= max_calls or actions >= max_actions:
                return finish("call_budget" if calls >= max_calls else "action_budget")
            if observation is None:
                local_queries = 0
                observation = (
                    initial_observation if initial_observation is not None else benchmark.observe()
                )
                initial_observation = None
                folder = out / f"observation-{actions:03d}"
                folder.mkdir()
                context, obs_message = observation_writer(observation, folder, instruction)
                messages.append(obs_message)
                observation_messages.append([len(messages) - 1])
                if serializer is None:
                    # Legacy sliding-eviction path: evict image bytes after keep_observations.
                    omitted_part = (
                        protocol_formatter.format_omitted_image()
                        if protocol_formatter is not None
                        else text("[Older image omitted; text retained.]")
                    )
                    for group in observation_messages[:-keep_observations]:
                        for index in group:
                            messages[index]["content"] = [
                                dict(omitted_part) if part["type"] == "image_url" else part
                                for part in messages[index]["content"]
                            ]
                event("observation", context=context, folder=str(folder.name))
                if on_observation is not None:
                    wrist_overlay_path = folder / "wrist_overlay.png"
                    if wrist_overlay_path.is_file():
                        with Image.open(wrist_overlay_path) as im:
                            overlay_img = im.copy()
                    else:
                        overlay_img = observation.wrist_rgb
                    on_observation(observation, actions, calls, overlay_img)
                completion = getattr(benchmark, "completion", None)
                if completion is not None:
                    context = dict(context, completion=completion)
                    if not actions:
                        event("completion_evidence", receipt=completion)
                if should_stop is not None and should_stop():
                    return finish("user_stopped")

            inference = messages
            boundary_hint = None
            if on_step_boundary is not None and boundary_kind is not None:
                kind_now = boundary_kind
                boundary_kind = None
                visible_context = dict(context)
                if progress_access != "default":
                    visible_context["completion"] = last_queried_completion
                decision = on_step_boundary(
                    kind=kind_now,
                    actions=actions,
                    calls=calls,
                    observation=observation,
                    context=visible_context,
                    transition=transition,
                    trigger=trigger,
                )
                if isinstance(decision, dict):
                    decision_action = decision.get("action")
                    if decision_action == "handoff":
                        event("boundary_handoff", detail=decision.get("detail"))
                        return finish("handoff", decision.get("detail"))
                    if decision_action == "inject_hint" and decision.get("hint"):
                        boundary_hint = decision["hint"]
                        event(
                            "boundary_hint",
                            hint=boundary_hint,
                            detail=decision.get("detail"),
                        )
            hierarchy_guidance = None
            if hierarchy is not None:
                from eta0.hierarchy import ControlStop, Frame

                try:
                    guidance = hierarchy.prepare(
                        instruction, Frame(folder, context, transition), actions, trigger, event
                    )
                except ControlStop as stop:
                    return finish(stop.reason, stop.detail)
                trigger = None
                if guidance:
                    hierarchy_guidance = guidance
                    if serializer is None:
                        if getattr(hierarchy, "advisory_only", False):
                            # Keep the action contract intact. Guidance lives only in this request.
                            latest = messages[-1]
                            inference = [
                                *messages[:-1],
                                dict(latest, content=[text(guidance), *latest["content"]]),
                            ]
                        else:
                            inference = [
                                dict(
                                    role="system",
                                    content=messages[0]["content"] + "\n" + guidance,
                                ),
                                *messages[1:],
                            ]
            if out_of_time():
                return finish("wall_time_budget")
            if serializer is not None:
                tail_hints = [h for h in (hierarchy_guidance, boundary_hint) if h]
                combined_hint = "\n\n".join(tail_hints) if tail_hints else None
                wire, layout_meta = serializer.build_wire(
                    messages,
                    attempt_context=attempt_context,
                    boundary_hint=combined_hint,
                    bind_observation_ids=bind_observation_ids,
                )
                if layout_meta["rolled_over"]:
                    event("context_stage_rollover", **layout_meta)
                    if context_compactor is not None:
                        context_compactor.memory = None
                        context_compactor.cutoff = 1
                        context_compactor.removed_indices.clear()
                        context_compactor.stripped_reasoning_indices.clear()
                if context_compactor is not None:
                    prefix_len = layout_meta["block1_messages"]
                    if prefix_len > 1:
                        wire = context_compactor.prepare(wire, prefix_len=prefix_len)
                    else:
                        wire = context_compactor.prepare(wire)
            else:
                if boundary_hint:
                    latest = inference[-1]
                    inference = [
                        *inference[:-1],
                        dict(latest, content=[text(boundary_hint), *latest["content"]]),
                    ]
                if attempt_context:
                    # Attach frozen examples to the latest decision inside tokenizer accounting.
                    latest = inference[-1]
                    inference = [
                        *inference[:-1],
                        dict(latest, content=[*attempt_context, *latest["content"]]),
                    ]
                wire = (
                    context_compactor.prepare(inference)
                    if context_compactor is not None
                    else copy.deepcopy(inference)
                )
                if bind_observation_ids:
                    wire = bind_observation_examples(wire)
            # Preparing the context can itself wait for a remote tokenizer.
            if should_stop is not None and should_stop():
                return finish("user_stopped")
            response = policy(wire)
            calls += 1
            event("response", response=response)
            choice = response["choices"][0]
            message = choice["message"]
            messages.append(
                {
                    "role": "assistant",
                    **{
                        key: message[key]
                        for key in ("content", "reasoning", "reasoning_content", "tool_calls")
                        if key in message
                    },
                }
            )
            try:
                allowed_finish = ("stop", "tool_calls") if message_parser is not None else ("stop",)
                if choice["finish_reason"] not in allowed_finish:
                    raise ValueError("incomplete generation")
                action = (
                    message_parser(message)
                    if message_parser is not None
                    else parse_action(message.get("content") or "")
                )
                if action.get("observation_id") != observation.robot.observation_id:
                    raise ValueError("stale or missing observation_id")
                if action.get("stage") == "finish":
                    if set(action) != {"stage", "observation_id"}:
                        raise ValueError("finish requires exactly stage and observation_id")
                    if hierarchy is not None:
                        trigger = "executor_finish"
                    if native_finish_feedback or hierarchy is not None:
                        successful = bool(benchmark.success())
                        feedback = dict(
                            stage="finish_feedback",
                            native_success=successful,
                            observation_id=observation.robot.observation_id,
                            executed_ticks=0,
                        )
                        if completion is not None and progress_access == "default":
                            feedback["completion"] = completion
                        event("finish_feedback", feedback=feedback)
                        if successful:
                            return finish("native_success")
                        boundary_kind = "finish_feedback"
                        finish_parts = (
                            protocol_formatter.format_finish_feedback(feedback)
                            if protocol_formatter is not None
                            else [
                                text(feedback),
                                text(
                                    "The environment has not judged this task successful. "
                                    "Continue from the current measured observation."
                                ),
                            ]
                        )
                        messages.append({"role": "user", "content": finish_parts})
                        continue
                    return finish("model_finish")
                if action.get("stage") == "check_task_completion":
                    if not query_available or completion is None:
                        raise ValueError("task progress tool unavailable in this episode")
                    if set(action) != {"stage", "observation_id"}:
                        raise ValueError(
                            "completion query requires exactly stage and observation_id"
                        )
                    if local_queries >= max_queries_per_observation:
                        raise ValueError("query budget for this observation exhausted")
                    queries += 1
                    completion_queries += 1
                    local_queries += 1
                    last_queried_completion = copy.deepcopy(completion)
                    event("completion_query", request=action, receipt=completion, executed_ticks=0)
                    messages.append({"role": "user", "content": [text(completion)]})
                    continue
                if action.get("stage") in query_stages:
                    if local_queries >= max_queries_per_observation:
                        raise ValueError("query budget for this observation exhausted")
                    annotated, query_feedback = run_query(action, observation)
                else:
                    benchmark.validate_action(action, observation)
            except (ValueError, TypeError, KeyError) as error:
                trigger = "rejected_action: " + str(error)
                boundary_kind = "rejection"
                rejected += 1
                event("rejection", error=str(error), executed=False)
                rej_parts = (
                    protocol_formatter.format_rejection(error)
                    if protocol_formatter is not None
                    else [text("Rejected: " + str(error))]
                )
                messages.append({"role": "user", "content": rej_parts})
                continue
            if action.get("stage") in query_stages:
                queries += 1
                local_queries += 1
                query_path = folder / f"query-{local_queries:02d}.png"
                annotated.save(query_path)
                event(
                    "visual_query",
                    request=action,
                    feedback=query_feedback,
                    image=str(query_path.relative_to(out)),
                    executed_ticks=0,
                )
                qf_part = (
                    protocol_formatter.format_query_feedback(
                        query_feedback,
                        queries_used=local_queries,
                        max_queries=max_queries_per_observation,
                    )
                    if protocol_formatter is not None
                    else text(query_feedback)
                )
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            qf_part,
                            image_part(query_path),
                        ],
                    }
                )
                # Associate all query images with the same observation for eviction.
                observation_messages[-1].append(len(messages) - 1)
                continue
            # Deliberately outside the validation handler. A physical failure is
            # never converted into a zero-execution validation error or retried.
            if out_of_time():
                return finish("wall_time_budget")
            if should_stop is not None and should_stop():
                return finish("user_stopped")
            event("action_started", action=action)
            executing = True
            feedback = benchmark.execute(action)
            executing = False
            actions += 1
            transition = dict(action=action, feedback=feedback)
            boundary_kind = "execution"
            event("execution", feedback=feedback)
            if getattr(benchmark, "completion", None) is not None:
                event("completion_evidence", receipt=benchmark.completion)
            if isinstance(feedback, dict) and any(
                feedback.get(k) for k in ("interrupted", "error")
            ):
                trigger = "controller_feedback"
            exec_parts = (
                protocol_formatter.format_execution(feedback)
                if protocol_formatter is not None
                else [text({"execution": feedback})]
            )
            messages.append({"role": "user", "content": exec_parts})
            observation = None
    except TimeoutError:
        if not executing and out_of_time():
            return finish("wall_time_budget")
        event("infrastructure_error", actions_completed=actions)
        raise
    except Exception:
        # Avoid copying exception strings that might contain network credentials.
        event("infrastructure_error", actions_completed=actions)
        raise

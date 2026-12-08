"""Boundary-gated v2 request controller: zero-token fast path, pragmatic clarification,
and stall-triggered surgical visual rescue (detect_only / hint_only / hint_and_reset).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from eta0.executor_led import EpisodeBudget, StallDetector
from eta0.harness import parse_action, text
from eta0.hierarchy import phrase
from eta0.request_harness import (
    PREPARATION_RETRIES,
    InvalidPreparation,
    PreparationFallback,
    image_url,
    parse_preparation,
)
from research.config import ResearchConfig
from research.xml_tools import feedback_xml, parse_xml_tool_call

PRAGMATIC_BRIEF_JSON = """Prepare one complete robot task before autonomous execution.
The original user goal and any user clarification answers are authoritative.
Preserve object identities, spatial relations, ordering, and end state.
Style: write one concise canonical English imperative instruction (about 8-18 words,
e.g. "pick up the red cup next to the box and place it on the tray").
Do NOT pad unambiguous targets with verbose appearance details (colors, materials,
or surface/burner sub-details).
If the goal is already clear and unambiguous in English, keep its wording unchanged
and do NOT ask a question.
CRITICAL: Camera image left/right may be reversed relative to the robot base reference frame.
Never invent image left/right directions; only preserve left/right wording if explicitly stated
by the user or confirmed in clarification answers. Otherwise distinguish objects by visible
appearance or landmark proximity.
Only return {"question":"..."} if genuinely missing user intent prevents a unique specification:
1. Multiple visible objects match the requested object (ask which one using visible landmarks).
2. Multiple parts of a single fixture match (e.g., top/middle/bottom drawer — ask which part).
3. Multiple objects must be assigned to multiple destinations with ambiguous pairing
   (e.g., "put each cup onto a coaster" when >=2 distinct items and >=2 destinations exist —
   ask which object goes onto which destination; never guess a pairing or invent unseen objects).
Never give a low-level action sequence, assume grasp/contact, or invent a demonstration.
Return ONLY the requested JSON object."""

PRAGMATIC_BRIEF_XML = """Prepare one complete robot task before autonomous execution.
The original user goal and any user clarification answers are authoritative.
Preserve object identities, spatial relations, ordering, and end state.
Style: write one concise canonical English imperative instruction (about 8-18 words,
e.g. "pick up the red cup next to the box and place it on the tray").
Do NOT pad unambiguous targets with verbose appearance details (colors, materials,
or surface/burner sub-details).
If the goal is already clear and unambiguous in English, keep its wording unchanged
and do NOT ask a question.
CRITICAL: Camera image left/right may be reversed relative to the robot base reference frame.
Never invent image left/right directions; only preserve left/right wording if explicitly stated
by the user or confirmed in clarification answers. Otherwise distinguish objects by visible
appearance or landmark proximity.
Invoke ask_clarification ONLY if genuinely missing user intent prevents a unique specification:
1. Multiple visible objects match the requested object (ask which one using visible landmarks).
2. Multiple parts of a single fixture match (e.g., top/middle/bottom drawer — ask which part).
3. Multiple objects must be assigned to multiple destinations with ambiguous pairing
   (e.g., "put each cup onto a coaster" when >=2 distinct items and >=2 destinations exist —
   ask which object goes onto which destination; never guess a pairing or invent unseen objects).
Never give a low-level action sequence, assume grasp/contact, or invent a demonstration.
Invoke exactly ONE XML tool call using <tool_call><function=...>...</function></tool_call>."""

RESCUE_BRIEF_JSON = """An autonomous robot executor has stalled on a physical manipulation task.
Inspect the current external and wrist RGB images, the original goal, confirmed user bindings,
the stall trigger summary, and any latest public completion evidence.
Provide one concise, visually grounded corrective diagnosis and next-focus brief
so the robot can recover.
CRITICAL: Camera image left/right may be reversed relative to the robot base reference frame;
describe objects by visible appearance and landmark relations instead of image left/right.
Never declare the task complete, never issue a stop command, never invent contact or poses,
and explicitly note uncertainty when visual evidence is ambiguous.
Return ONLY JSON with exactly these fields:
{"diagnosis":"one short sentence of observed bottleneck",
 "guidance":"one short corrective focus preserving the original goal",
 "uncertainty":"what remains unverified from RGB alone"}"""

RESCUE_BRIEF_XML = """An autonomous robot executor has stalled on a physical manipulation task.
Inspect the current external and wrist RGB images, the original goal, confirmed user bindings,
the stall trigger summary, and any latest public completion evidence.
Provide one concise, visually grounded corrective diagnosis and next-focus brief
so the robot can recover.
CRITICAL: Camera image left/right may be reversed relative to the robot base reference frame;
describe objects by visible appearance and landmark relations instead of image left/right.
Never declare the task complete, never issue a stop command, never invent contact or poses,
and explicitly note uncertainty when visual evidence is ambiguous.
Invoke exactly ONE XML tool call:
<tool_call>
<function=rescue_handoff>
<parameter=diagnosis>
one short sentence of observed bottleneck
</parameter>
<parameter=guidance>
one short corrective focus preserving the original goal
</parameter>
<parameter=uncertainty>
what remains unverified from RGB alone
</parameter>
</function>
</tool_call>"""


CAMERA_FRAME_NOTICE = (
    "Camera image left/right may be reversed relative to the robot0_base task reference frame "
    "(see external RGB vs measured pose). Verify orientation and contact from live observations."
)

# Canonical unambiguous LIBERO spatial/object/goal verbs & disambiguators.
_UNDERSPECIFIED_PATTERNS = (
    re.compile(r"\bpick\s+up\s+the\s+black\s+bowl\s+and\b", re.I),
    re.compile(r"\b(?:put|place|move)\s+the\s+black\s+bowl\s+(?:on|onto)\s+the\s+plate\b", re.I),
    re.compile(r"\b(?:pick up|put|place|move)\s+the\s+mug\s+(?:and|on|in|into|onto)\b", re.I),
    re.compile(r"\beach\s+(?:mug|bowl|pot|cup|object)\b", re.I),
    re.compile(
        r"\b(?:on|in|into|onto)\s+a\s+(?:plate|drawer|shelf|rack|basket|compartment)\b", re.I
    ),
    re.compile(r"\b(?:open|close)\s+the\s+drawer\b", re.I),
    re.compile(r"\b(?:that|this)\s+(?:bowl|mug|bottle|box|can|drawer|pot)\b", re.I),
    re.compile(r"\bput\s+it\s+(?:away|there|over there)\b", re.I),
)
_INDIRECT_MARKERS = (
    re.compile(
        r"\b(?:can you|could you|would you|please help|get ready|make .* ready|tidy up|clear)\b",
        re.I,
    ),
    re.compile(r"\b(?:something|somehow|one of the)\b", re.I),
)


def classify_route(goal: str, *, routing_mode: str = "selective_fast_path") -> dict:
    """Zero-upper-call router separating clear direct goals from pragmatic requests."""
    if routing_mode == "always_direct":
        return {"route": "direct_pass_through", "reasons": ["config_always_direct"]}
    if routing_mode == "always_upper":
        return {"route": "upper_prepare", "reasons": ["config_always_upper"]}

    cleaned = " ".join(goal.split())
    reasons = []
    if any(ord(ch) > 127 for ch in cleaned):
        reasons.append("non_ascii_or_cross_lingual")
    for pattern in _UNDERSPECIFIED_PATTERNS:
        if pattern.search(cleaned):
            reasons.append("potentially_underspecified_reference")
            break
    for pattern in _INDIRECT_MARKERS:
        if pattern.search(cleaned):
            reasons.append("indirect_or_colloquial_phrasing")
            break
    if "?" in cleaned:
        reasons.append("interrogative_request")
    if reasons:
        return {"route": "upper_prepare", "reasons": reasons}
    return {"route": "direct_pass_through", "reasons": ["canonical_clear_english"]}


def _call_upper_json(chat, messages, budget, log, *, parser, event_prefix):
    max_tokens = 1500
    for retry in range(PREPARATION_RETRIES + 1):
        try:
            with budget.upper_interval():
                response = chat(messages, deadline=budget.upper_deadline, max_tokens=max_tokens)
                return parser(response, retry)
        except (InvalidPreparation, json.JSONDecodeError, UnicodeDecodeError) as exc:
            cause = str(exc) if isinstance(exc, InvalidPreparation) else "invalid_response_json"
            log(f"{event_prefix}_invalid", retry=retry, cause=cause, max_tokens=max_tokens)
            if retry == PREPARATION_RETRIES:
                raise PreparationFallback(cause) from exc
            if cause == "truncated":
                max_tokens = 4096
        except TimeoutError as exc:
            raise PreparationFallback("upper_timeout") from exc
    raise PreparationFallback("exhausted_retries")


def _parse_rescue_response(response, log, retry, *, protocol: str = "xml"):
    try:
        choice = response["choices"][0]
        reason = choice["finish_reason"]
        content = choice["message"].get("content")
    except (KeyError, IndexError, TypeError, AttributeError):
        raise InvalidPreparation("invalid_response") from None
    usage = response.get("usage")
    log(
        "rescue_response",
        retry=retry,
        protocol=protocol,
        finish_reason=reason,
        completion_tokens=usage.get("completion_tokens") if isinstance(usage, dict) else None,
        content_chars=len(content) if isinstance(content, str) else 0,
    )
    if choice["message"].get("refusal") or reason == "content_filter":
        raise InvalidPreparation("refused")
    if reason == "length":
        raise InvalidPreparation("truncated")
    if reason != "stop" or not isinstance(content, str) or not content.strip():
        raise InvalidPreparation("empty_or_incomplete")
    try:
        if protocol == "xml":
            tool_name, data = parse_xml_tool_call(content)
            if tool_name != "rescue_handoff":
                raise ValueError(f"unexpected rescue tool: {tool_name}")
        else:
            data = parse_action(content)
        expected = {"diagnosis", "guidance", "uncertainty"}
        if set(data) != expected:
            raise ValueError("unexpected rescue fields")
        return {k: phrase(data[k]) for k in ("diagnosis", "guidance", "uncertainty")}
    except (ValueError, IndexError):
        raise InvalidPreparation("invalid_rescue_payload") from None


def prepare_pragmatic(
    chat,
    observation,
    goal: str,
    dialogue: list[dict],
    *,
    rewrite: bool,
    clarify: bool,
    max_turns: int,
    ask,
    budget: EpisodeBudget,
    log,
    frame_dir: Path | None = None,
    experience_candidates: list[dict] = (),
    protocol: str = "xml",
):
    """Run bounded request-boundary pragmatic grounding & optional experience selection."""
    fields = {}
    if rewrite:
        fields["instruction"] = "one concise canonical English robot instruction (about 8-18 words)"
    if experience_candidates:
        fields["experience_id"] = "one listed experience card id, or none"
    if not fields:
        fields["instruction"] = "the confirmed goal"

    if protocol == "xml":
        tag_lines = "\n".join(f"<parameter={k}>\n{v}\n</parameter>" for k, v in fields.items())
        prompt = (
            PRAGMATIC_BRIEF_XML
            + "\nTool 1 (proceed to execution):\n<tool_call>\n<function=handoff_task>\n"
            + tag_lines
            + "\n</function>\n</tool_call>"
        )
        if clarify:
            prompt += (
                "\nTool 2 (ONLY if user intent is genuinely ambiguous among visible candidates, "
                "fixture parts, or object-to-destination pairings):"
                "\n<tool_call>\n<function=ask_clarification>\n"
                "<parameter=question>\none specific disambiguating question\n</parameter>\n"
                "</function>\n</tool_call>"
            )
    else:
        prompt = (
            PRAGMATIC_BRIEF_JSON + "\nReturn JSON with exactly these fields: " + json.dumps(fields)
        )
        if clarify:
            prompt += (
                "\nOnly if user intent is genuinely ambiguous among visible candidates, "
                "fixture parts, or object-to-destination pairings, "
                'you may instead return {"question":"one specific disambiguating question"}.'
            )
    if frame_dir is not None:
        frame_dir.mkdir(parents=True, exist_ok=True)
    views = [
        text("Current external RGB"),
        image_url(observation.external_rgb, frame_dir / "external.jpg" if frame_dir else None),
        text("Current wrist RGB"),
        image_url(observation.wrist_rgb, frame_dir / "wrist.jpg" if frame_dir else None),
    ]
    exp_ids = [c["id"] for c in experience_candidates]

    while True:
        payload = {
            "original_goal": goal,
            "dialogue": dialogue,
            "reference_frame": observation.robot.reference_frame,
            "camera_notice": CAMERA_FRAME_NOTICE,
        }
        if experience_candidates:
            payload["experience_candidates"] = experience_candidates
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": [text(payload), *views]},
        ]

        def _parse(resp, retry):
            try:
                choice = resp["choices"][0]
                content = choice["message"].get("content")
            except (KeyError, IndexError, TypeError, AttributeError):
                raise InvalidPreparation("invalid_response") from None
            if protocol == "json" and not experience_candidates:
                return parse_preparation(resp, fields, [], clarify, log, retry)
            reason = choice.get("finish_reason")
            usage = resp.get("usage")
            log(
                "preparation_response",
                retry=retry,
                protocol=protocol,
                finish_reason=reason,
                completion_tokens=usage.get("completion_tokens")
                if isinstance(usage, dict)
                else None,
                content_chars=len(content) if isinstance(content, str) else 0,
            )
            if choice["message"].get("refusal") or reason == "content_filter":
                raise ValueError("upper preparation declined")
            if reason == "length":
                raise InvalidPreparation("truncated")
            if reason != "stop" or not isinstance(content, str) or not content.strip():
                raise InvalidPreparation("empty_content")
            try:
                if protocol == "xml":
                    tool_name, data = parse_xml_tool_call(content)
                    if tool_name == "ask_clarification":
                        if not clarify or set(data) != {"question"}:
                            raise ValueError("unexpected ask_clarification call")
                        return {"question": phrase(data["question"])}
                    if tool_name != "handoff_task":
                        raise ValueError(f"unexpected prepare tool: {tool_name}")
                    if set(data) != set(fields):
                        raise ValueError("unexpected XML fields")
                    if "instruction" in data:
                        data["instruction"] = phrase(data["instruction"])
                    if "experience_id" in data:
                        raw_exp = data["experience_id"].strip()
                        if not raw_exp or raw_exp.casefold() in {"none", "null"}:
                            data["experience_id"] = None
                        elif raw_exp not in exp_ids:
                            raise ValueError("unknown experience_id")
                        else:
                            data["experience_id"] = raw_exp
                    return data

                data = parse_action(content)
                if clarify and set(data) == {"question"}:
                    return {"question": phrase(data["question"])}
                if set(data) != set(fields):
                    raise ValueError("unexpected fields")
                if "instruction" in data:
                    data["instruction"] = phrase(data["instruction"])
                if data.get("experience_id") is not None and data["experience_id"] not in exp_ids:
                    raise ValueError("unknown experience_id")
                return data
            except (ValueError, IndexError):
                raise InvalidPreparation("invalid_payload") from None

        data = _call_upper_json(
            chat, messages, budget, log, parser=_parse, event_prefix="preparation"
        )
        if "question" in data:
            question = data["question"]
            log("clarification_question", question=question, turn=len(dialogue) + 1)
            if ask is None or len(dialogue) >= max_turns:
                return None, None, question
            answer = ask(question)
            if not answer or not str(answer).strip():
                return None, None, question
            dialogue.append({"question": question, "answer": phrase(str(answer))})
            log("clarification_answer", **dialogue[-1], turn=len(dialogue))
            continue
        return data.get("instruction", goal), data.get("experience_id"), None


def diagnose_stall(
    chat,
    observation,
    *,
    original_goal: str,
    grounded_instruction: str,
    dialogue: list[dict],
    stall_reason: str,
    actions_so_far: int,
    latest_completion,
    latest_feedback,
    budget: EpisodeBudget,
    log,
    frame_dir: Path | None = None,
    protocol: str = "xml",
) -> dict:
    """Single-shot visual root-cause diagnosis when StallDetector fires."""
    if frame_dir is not None:
        frame_dir.mkdir(parents=True, exist_ok=True)
    views = [
        text("Current external RGB"),
        image_url(observation.external_rgb, frame_dir / "external.jpg" if frame_dir else None),
        text("Current wrist RGB"),
        image_url(observation.wrist_rgb, frame_dir / "wrist.jpg" if frame_dir else None),
    ]
    payload = {
        "original_goal": original_goal,
        "grounded_instruction": grounded_instruction,
        "confirmed_user_bindings": dialogue,
        "stall_trigger": stall_reason,
        "actions_executed_so_far": actions_so_far,
        "latest_public_completion": latest_completion,
        "latest_execution_feedback": latest_feedback,
        "latest_measured_state": observation.state,
        "reference_frame": observation.robot.reference_frame,
        "camera_notice": CAMERA_FRAME_NOTICE,
    }
    messages = [
        {"role": "system", "content": RESCUE_BRIEF_XML if protocol == "xml" else RESCUE_BRIEF_JSON},
        {"role": "user", "content": [text(payload), *views]},
    ]
    return _call_upper_json(
        chat,
        messages,
        budget,
        log,
        parser=lambda resp, retry: _parse_rescue_response(resp, log, retry, protocol=protocol),
        event_prefix="rescue",
    )


def build_non_amnesic_handoff_context(
    *,
    original_goal: str,
    grounded_instruction: str,
    dialogue: list[dict],
    latest_completion,
    rescue_diagnosis: dict,
    session_number: int,
    prior_actions: int,
    executor_protocol: str = "json",
) -> list[dict]:
    """Build clean-session handoff packet preserving all non-ephemeral state."""
    packet = {
        "kind": "non_amnesic_rescue_handoff_v2",
        "session_number": session_number,
        "prior_physical_actions_completed": prior_actions,
        "original_goal": original_goal,
        "confirmed_grounded_instruction": grounded_instruction,
        "confirmed_user_bindings": dialogue,
        "latest_public_completion": latest_completion,
        "camera_and_frame_notice": CAMERA_FRAME_NOTICE,
        "visual_rescue_diagnosis": rescue_diagnosis,
        "authority": (
            "The physical scene continues from the current state; do not assume prior grasps "
            "succeeded. Preserve completed subgoals and follow the original goal + bindings."
        ),
    }
    if executor_protocol == "xml_action":
        return [text(feedback_xml(packet, root_name="handoff"))]
    return [text(packet)]


def run_research_request(
    adapter,
    *,
    goal: str,
    output: str | Path,
    execute_session,
    config: ResearchConfig,
    chat=None,
    ask=None,
    experience_library=None,
    exclude_task_names: set[str] | frozenset[str] = frozenset(),
    exclude_families: set[str] | frozenset[str] = frozenset(),
    lower_call_counter=None,
    progress_access: str = "on_request",
) -> dict:
    """Run one full-budget research-v2 request across selective prepare + stall rescue sessions.

    execute_session(path, budget, max_actions, max_calls, obs, instruction,
                    context, session_num, on_step_boundary)
    runs one isolated inference session on the live physical adapter.
    """
    if (
        config.routing_mode == "always_upper"
        or config.rescue_mode in {"hint_only", "hint_and_reset"}
    ) and chat is None:
        raise ValueError("upper chat endpoint required for enabled research-v2 features")

    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    request_deadline = started + config.total_wall_seconds

    def remaining_total_wall_s() -> float:
        return max(0.0, request_deadline - time.monotonic())

    def log(event: str, **data):
        with (out / "events.jsonl").open("a") as stream:
            stream.write(
                json.dumps({"event": event, "time": time.time(), **data}, ensure_ascii=False) + "\n"
            )

    upper_calls = 0
    upper_s = 0.0
    preparation_fallbacks = 0
    rescue_fallbacks = 0
    rescues_used = 0
    stall_triggers: list[dict] = []
    dialogue: list[dict] = []
    sessions: list[dict] = []
    question = None
    reason = "native_success"
    error_type = None

    def call_upper(*args, **kwargs):
        nonlocal upper_calls
        if upper_calls >= config.max_upper_calls:
            raise PreparationFallback("upper_call_budget")
        upper_calls += 1
        return chat(*args, **kwargs)

    # Initial observation & P0 zero-upper-call route decision.
    obs = adapter.observe()
    initial_view = hashlib.sha256(obs.external_rgb.convert("RGB").tobytes()).hexdigest()
    route_info = classify_route(goal, routing_mode=config.routing_mode)
    log("route_decided", **route_info, goal=goal)

    grounded_instruction = goal
    selected_experience_id = None

    # P0 Selective Pragmatic Preparation (0 upper calls when direct_pass_through!).
    need_upper_prepare = route_info["route"] == "upper_prepare" or (
        config.experience_mode != "off" and experience_library is not None
    )
    if need_upper_prepare and chat is not None:
        exp_candidates = (
            experience_library.candidates(
                goal,
                exclude_initial_state_sha256=adapter.meta.get("initial_state_sha256"),
                exclude_task_names=exclude_task_names,
                exclude_families=exclude_families,
            )
            if config.experience_mode != "off" and experience_library is not None
            else []
        )
        rem_total_for_prep = remaining_total_wall_s()
        prep_upper_cap = min(rem_total_for_prep, max(0.0, config.upper_wall_seconds - upper_s))
        prep_budget = EpisodeBudget(max(0.001, rem_total_for_prep), prep_upper_cap)
        log("preparation_started", experience_candidates=[c["id"] for c in exp_candidates])
        try:
            grounded_instruction, selected_experience_id, question = prepare_pragmatic(
                call_upper,
                obs,
                goal,
                dialogue,
                rewrite=config.rewrite,
                clarify=config.clarify,
                max_turns=config.max_clarification_turns,
                ask=ask,
                budget=prep_budget,
                log=log,
                frame_dir=out / "preparation-01",
                experience_candidates=exp_candidates,
                protocol=config.upper_protocol,
            )
        except PreparationFallback as exc:
            grounded_instruction, selected_experience_id, question = goal, None, None
            preparation_fallbacks += 1
            log("preparation_fallback", cause=str(exc), upper_calls=upper_calls)
        except (ValueError, TypeError, KeyError, IndexError, OSError, RuntimeError) as exc:
            reason = "preparation_error"
            error_type = type(exc).__name__
            log(reason, error_type=error_type)
            grounded_instruction = goal
        finally:
            upper_s += prep_budget.upper_elapsed

    if question is not None and reason != "preparation_error":
        reason = "needs_clarification"
    elif reason != "preparation_error":
        # Unified full-request resource accounting across all sessions (prep + rescue + execution).
        used_actions = 0
        used_calls = 0
        pending_rescue_diagnosis = None
        last_authorized_completion = (
            getattr(adapter, "completion", None) if progress_access == "default" else None
        )
        current_obs = obs

        for session_num in range(1, config.max_sessions + 1):
            if adapter.success():
                reason = "native_success"
                break
            endpoint_calls = int(lower_call_counter()) if callable(lower_call_counter) else 0
            effective_used_calls = max(used_calls, endpoint_calls)
            rem_actions = config.total_max_actions - used_actions
            rem_calls = config.total_max_calls - effective_used_calls
            rem_total_s = remaining_total_wall_s()
            if rem_actions <= 0:
                reason = "action_budget"
                break
            if rem_calls <= 0:
                reason = "call_budget"
                break
            if rem_total_s <= 0:
                reason = "wall_time_budget"
                break

            if current_obs is None:
                current_obs = adapter.observe()

            session_context = []
            if pending_rescue_diagnosis is not None:
                session_context.extend(
                    build_non_amnesic_handoff_context(
                        original_goal=goal,
                        grounded_instruction=grounded_instruction,
                        dialogue=dialogue,
                        latest_completion=last_authorized_completion,
                        rescue_diagnosis=pending_rescue_diagnosis,
                        session_number=session_num,
                        prior_actions=used_actions,
                        executor_protocol=config.executor_protocol,
                    )
                )
                pending_rescue_diagnosis = None
            elif dialogue or grounded_instruction != goal:
                clarify_packet = {
                    "original_goal": goal,
                    "user_clarifications": dialogue,
                    "grounded_instruction": grounded_instruction,
                    "camera_and_frame_notice": CAMERA_FRAME_NOTICE,
                    "authority": "Preserve the original task and user answers.",
                }
                session_context.append(
                    text(
                        feedback_xml(clarify_packet, root_name="handoff")
                        if config.executor_protocol == "xml_action"
                        else clarify_packet
                    )
                )

            if (
                selected_experience_id
                and experience_library is not None
                and config.experience_mode != "off"
            ):
                session_context.extend(
                    experience_library.render(selected_experience_id, mode=config.experience_mode)
                )

            rem_upper_cap = min(rem_total_s, max(0.0, config.upper_wall_seconds - upper_s))
            session_budget = EpisodeBudget(rem_total_s, rem_upper_cap)
            # Keep total request wall-clock strictly bounded across prep, rescue, and execution.
            session_budget.lower_deadline = lambda dl=request_deadline: dl
            detector = (
                StallDetector(
                    failures=config.stall_failures,
                    plateau=config.stall_plateau,
                    tracking_mm=config.stall_tracking_mm,
                    tracking_count=config.stall_tracking_count,
                    allow_pose_only_stall=(progress_access != "default"),
                    heartbeat_interval=config.stall_heartbeat_interval,
                )
                if config.rescue_mode != "off"
                else None
            )

            rescue_state = {"handoff_diagnosis": None}

            def _make_boundary_handler(
                cur_detector, cur_session_num, cur_used_actions, cur_budget, cur_rescue_state
            ):
                def on_step_boundary(
                    *, kind, actions, calls, observation, context, transition, trigger
                ):
                    nonlocal rescues_used, rescue_fallbacks, upper_s, last_authorized_completion
                    if cur_detector is None:
                        return None
                    authorized_completion = context.get("completion")
                    if authorized_completion is not None:
                        last_authorized_completion = authorized_completion
                    fb = (transition or {}).get("feedback") if kind == "execution" else None
                    stall_reason = cur_detector.observe(
                        kind,
                        fb,
                        authorized_completion,
                        context.get("measured_state"),
                    )
                    if not stall_reason:
                        return None
                    trigger_record = {
                        "session": cur_session_num,
                        "global_actions": cur_used_actions + actions,
                        "session_actions": actions,
                        "kind": kind,
                        "stall_reason": stall_reason,
                        "rescue_mode": config.rescue_mode,
                    }
                    stall_triggers.append(trigger_record)
                    log("stall_detected", **trigger_record)

                    if config.rescue_mode == "detect_only":
                        return None
                    if rescues_used >= config.max_rescues:
                        log("rescue_skipped", reason="max_rescues_reached", **trigger_record)
                        return None
                    if (
                        config.rescue_mode == "hint_and_reset"
                        and cur_session_num >= config.max_sessions
                    ):
                        log("rescue_skipped", reason="max_sessions_reached", **trigger_record)
                        return None

                    rescue_idx = rescues_used + 1
                    before_upper = cur_budget.upper_elapsed
                    try:
                        diag = diagnose_stall(
                            call_upper,
                            observation,
                            original_goal=goal,
                            grounded_instruction=grounded_instruction,
                            dialogue=dialogue,
                            stall_reason=stall_reason,
                            actions_so_far=cur_used_actions + actions,
                            latest_completion=context.get("completion"),
                            latest_feedback=fb,
                            budget=cur_budget,
                            log=log,
                            frame_dir=out / f"rescue-{rescue_idx:02d}",
                            protocol=config.upper_protocol,
                        )
                    except PreparationFallback as exc:
                        rescue_fallbacks += 1
                        log("rescue_fallback", cause=str(exc), **trigger_record)
                        return None
                    finally:
                        upper_s += cur_budget.upper_elapsed - before_upper

                    rescues_used += 1
                    log(
                        "rescue_diagnosed",
                        rescue_index=rescue_idx,
                        diagnosis=diag,
                        **trigger_record,
                    )

                    if config.rescue_mode == "hint_only":
                        hint_payload = {
                            "kind": "surgical_visual_rescue_hint_v2",
                            "stall_trigger": stall_reason,
                            "camera_and_frame_notice": CAMERA_FRAME_NOTICE,
                            **diag,
                        }
                        rendered_hint = (
                            feedback_xml(hint_payload, root_name="rescue_hint")
                            if config.executor_protocol == "xml_action"
                            else hint_payload
                        )
                        return {
                            "action": "inject_hint",
                            "hint": rendered_hint,
                            "detail": trigger_record,
                        }

                    cur_rescue_state["handoff_diagnosis"] = diag
                    return {
                        "action": "handoff",
                        "detail": {**trigger_record, "rescue_index": rescue_idx},
                    }

                return on_step_boundary

            boundary_cb = (
                _make_boundary_handler(
                    detector, session_num, used_actions, session_budget, rescue_state
                )
                if detector is not None
                else None
            )

            log(
                "session_started",
                session=session_num,
                instruction=grounded_instruction,
                experience_id=selected_experience_id,
                remaining_actions=rem_actions,
                remaining_calls=rem_calls,
                remaining_wall_s=round(rem_total_s, 2),
            )
            session_dir = out / f"session-{session_num:02d}"
            res = execute_session(
                session_dir,
                session_budget,
                rem_actions,
                rem_calls,
                current_obs,
                grounded_instruction,
                session_context,
                session_num,
                boundary_cb,
            )
            current_obs = None
            sessions.append(res)
            used_actions += int(res.get("actions", 0))
            used_calls += int(res.get("calls", 0))
            reason = res["reason"]
            log(
                "session_finished",
                session=session_num,
                reason=reason,
                success=res["success"],
                actions=res.get("actions", 0),
                calls=res.get("calls", 0),
            )
            if res["success"]:
                break
            if reason == "handoff" and rescue_state["handoff_diagnosis"] is not None:
                pending_rescue_diagnosis = rescue_state["handoff_diagnosis"]
                continue
            break

    final_result = {
        "schema_version": "research-v2-result-v1",
        "arm_name": config.arm_name,
        "config_sha256": config.to_record()["config_sha256"],
        "reason": reason,
        "success": bool(adapter.success()),
        "route": route_info,
        "original_goal": goal,
        "grounded_instruction": grounded_instruction,
        "selected_experience_id": selected_experience_id,
        "dialogue": dialogue,
        "clarification_turns": len(dialogue),
        "question": question,
        "sessions": sessions,
        "session_count": len(sessions),
        "stall_triggers": stall_triggers,
        "rescues_used": rescues_used,
        "upper_calls": upper_calls,
        "preparation_fallbacks": preparation_fallbacks,
        "rescue_fallbacks": rescue_fallbacks,
        "error_type": error_type,
        "actions": sum(int(s.get("actions", 0)) for s in sessions),
        "calls": sum(int(s.get("calls", 0)) for s in sessions),
        "completion_queries": sum(int(s.get("completion_queries", 0)) for s in sessions),
        "lower_wall_s": sum(float(s.get("lower_wall_s", 0.0)) for s in sessions),
        "upper_wall_s": upper_s,
        "elapsed_s": time.monotonic() - started,
        "initial_external_rgb_sha256": initial_view,
        "experience_library_sha256": experience_library.digest if experience_library else None,
    }
    (out / "RESULT.json").write_text(json.dumps(final_result, indent=2, ensure_ascii=False) + "\n")
    return final_result

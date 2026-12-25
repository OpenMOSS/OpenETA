"""Passive observer for pinned LIBERO native success calls; no MuJoCo import."""

from __future__ import annotations

import copy
import inspect
from contextlib import contextmanager
from pathlib import Path

from ..packs import PackError, TaskPack
from ..protocol import CachedAdapter


class NativeSuccessTrace:
    """Observe calls already made by step/reward; never initiate a check."""

    def __init__(self):
        self.latest: bool | None = None
        self.calls = 0
        self.predicates = []
        self.goals = None

    @contextmanager
    def observe(self, env):
        self.latest, self.calls = None, 0
        existed = "_check_success" in vars(env)
        saved = vars(env).get("_check_success")
        original = env._check_success
        pred_existed = "_eval_predicate" in vars(env)
        pred_saved = vars(env).get("_eval_predicate")
        predicate = getattr(env, "_eval_predicate", None)
        rows = []
        active = False

        def boolean(result):
            if type(result) is bool:
                return result
            if type(result).__module__ == "numpy" and type(result).__name__ in ("bool", "bool_"):
                return bool(result)
            return None

        def evaluate(state, *args, **kwargs):
            descriptor = copy.deepcopy(state)
            result = predicate(state, *args, **kwargs)
            if active:
                rows.append((descriptor, boolean(result)))
            return result

        def check(*args, **kwargs):
            nonlocal active
            rows.clear()
            goals = copy.deepcopy(getattr(env, "parsed_problem", {}).get("goal_state"))
            active = True
            try:
                result = original(*args, **kwargs)
            finally:
                active = False
            # Native predicates can return Python or NumPy booleans. Normalize
            # only the recording; preserve the original native return value.
            if type(result) is bool:
                self.latest = result
            elif type(result).__module__ == "numpy" and type(result).__name__ in ("bool", "bool_"):
                self.latest = bool(result)
            else:
                self.latest = None
            self.calls += 1
            self.predicates = copy.deepcopy(rows)
            self.goals = goals
            return result

        env._check_success = check
        self.predicates, self.goals = [], None
        if predicate is not None:
            env._eval_predicate = evaluate
        try:
            yield
        finally:
            if existed:
                env._check_success = saved
            else:
                delattr(env, "_check_success")
            if predicate is not None:
                if pred_existed:
                    env._eval_predicate = pred_saved
                else:
                    delattr(env, "_eval_predicate")


def require_method_source(method, path: Path) -> None:
    try:
        if Path(inspect.getsourcefile(method)).resolve() != path.resolve():
            raise PackError("runtime_source_mismatch")
    except PackError:
        raise
    except Exception:
        raise PackError("runtime_source_unavailable") from None


class LiberoAdapter(CachedAdapter):
    profiles = ("native_status_v1", "native_goal_semantics_v1")
    # Audited single-predicate tasks only. No decomposition of a false AND.
    SINGLE_GOALS = {
        "put_the_wine_bottle_on_the_rack": ["on", "wine_bottle_1", "wine_rack_1_top_region"],
        "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy": [
            "in",
            "black_book_1",
            "desk_caddy_1_back_contain_region",
        ],
    }

    def __init__(self, pack: TaskPack, task_id: str, env, source_root: str | Path, **kwargs):
        super().__init__(pack, task_id, **kwargs)
        if pack.benchmark != "libero":
            raise PackError("wrong_benchmark")
        root = Path(source_root).resolve()
        pack.verify_sources(root, task_id)
        binding = pack.task(task_id)["binding"]
        expected_bddl = pack.source_path(root, binding["task_source"])
        try:
            if Path(env.bddl_file_name).resolve() != expected_bddl:
                raise PackError("runtime_task_mismatch")
            evaluator = pack.source_path(root, binding["evaluator_source"])
            require_method_source(env._check_success, evaluator)
            require_method_source(env._eval_predicate, evaluator)
            require_method_source(env.step, pack.source_path(root, "base"))
            require_method_source(env.reward, pack.source_path(root, "base"))
        except PackError:
            raise
        except Exception:
            raise PackError("runtime_binding_unavailable") from None
        self._env = env
        self._expected_bddl = expected_bddl
        self._method = env._check_success
        self._predicate = env._eval_predicate
        self._step, self._reward = env.step, env.reward
        self._trace = NativeSuccessTrace()
        self.profiles = tuple(pack.task(task_id)["profiles"])

    @contextmanager
    def observe_transition(self, action_index: int):
        with self._transition(action_index):
            if Path(self._env.bddl_file_name).resolve() != self._expected_bddl:
                raise PackError("runtime_task_changed")
            if (
                self._env._check_success != self._method
                or self._env._eval_predicate != self._predicate
            ):
                raise PackError("runtime_method_changed")
            if self._env.step != self._step or self._env.reward != self._reward:
                raise PackError("runtime_method_changed")
            with self._trace.observe(self._env):
                yield
            if self._trace.latest is not None:
                feedback = None
                choices = {}
                expected = self.SINGLE_GOALS.get(self.task_id)
                goal = self._env.parsed_problem.get("goal_state")
                if expected and goal == [expected]:
                    feedback = {
                        "schema": "openeta_bench.native_goal_feedback.v1",
                        "profile": "native_goal_semantics_v1",
                        "source_action_index": action_index,
                        "evidence": "last_native_evaluation",
                        "native_evaluator_calls_added": 0,
                        "requirement_id": "target_region",
                        "description": self.pack.task(self.task_id)["requirements"][0][
                            "description"
                        ],
                        "satisfied_in_last_evaluation": self._trace.latest,
                    }
                    choices["native_goal_semantics_v1"] = feedback
                task = self.pack.task(self.task_id)
                descriptors = task.get("native_goals")
                expected_goals = [g["predicate"] for g in descriptors] if descriptors else None
                # Bind both the goals at evaluation time and the current goals.
                # Never decompose a false aggregate without observed leaf calls.
                if (
                    expected_goals
                    and goal == expected_goals
                    and self._trace.goals == expected_goals
                ):
                    observed = self._trace.predicates
                    exact = [row[0] for row in observed] == expected_goals
                    reqs = {r["id"]: r for r in task["requirements"]}
                    choices["native_goal_conditions_v1"] = {
                        "schema": "openeta_bench.native_goal_feedback.v2",
                        "profile": "native_goal_conditions_v1",
                        "source_action_index": action_index,
                        "evidence": "last_native_evaluation",
                        "native_evaluator_calls_added": 0,
                        "conditions": [
                            {
                                "requirement_id": g["requirement_id"],
                                "description": reqs[g["requirement_id"]]["description"],
                                "satisfied_in_last_evaluation": observed[i][1] if exact else None,
                            }
                            for i, g in enumerate(descriptors)
                        ],
                    }
                if choices:
                    feedback = next(iter(choices.values()))
                self._seal(
                    {
                        "success": self._trace.latest,
                        "terminal": None,
                        "semantics": "last_native_evaluation",
                        "source": "libero._check_success",
                    },
                    feedback,
                    by_profile=choices,
                )

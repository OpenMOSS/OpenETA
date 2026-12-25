"""Cache-only public query protocol and episode lifecycle."""

from __future__ import annotations

import copy
import json
from contextlib import contextmanager
from threading import RLock
from time import perf_counter_ns
from typing import Protocol

from .packs import TaskPack

SCHEMA = "openeta_bench.completion.v1"


class CompletionProvider(Protocol):
    def check(self, episode_id: str, action_index: int, *, profile: str) -> dict: ...


class CachedAdapter:
    """Trusted simulator-side base. check() never calls subclass/native code."""

    profiles: tuple[str, ...] = ("native_status_v1",)
    evidence_mode = "source_bound_adapter"

    def __init__(self, pack: TaskPack, task_id: str, *, max_queries: int | None = None):
        pack.task(task_id)
        if max_queries is not None and (type(max_queries) is not int or max_queries < 0):
            raise ValueError("invalid_query_budget")
        self.pack, self.task_id = pack, task_id
        self.max_queries = max_queries
        self._lock = RLock()
        self._episodes: set[str] = set()
        self._episode: str | None = None
        self._index = 0
        self._busy = False
        self._cache: dict | None = None
        self._queries = 0
        self._reason = "no_native_evaluation"
        self.query_log: list[dict] = []

    def capabilities(self) -> dict:
        return {
            "benchmark": self.pack.benchmark,
            "task_id": self.task_id,
            "profiles": list(self.profiles),
            "query_source": "sealed_public_cache",
            "requires_owned_state_boundary": True,
            "query_advances_physics": False,
            "max_queries": self.max_queries,
            "evidence_mode": self.evidence_mode,
        }

    def begin_episode(self, episode_id: str) -> None:
        with self._lock:
            if self._busy:
                raise ValueError("transition_in_progress")
            if not isinstance(episode_id, str) or not episode_id or episode_id in self._episodes:
                raise ValueError("episode_id_must_be_new")
            self._episodes.add(episode_id)
            self._episode, self._index, self._queries = episode_id, 0, 0
            self._cache, self._reason = None, "no_native_evaluation"

    def invalidate(self) -> None:
        with self._lock:
            self._cache, self._reason = None, "unknown_transition_outcome"

    @contextmanager
    def _transition(self, action_index: int):
        with self._lock:
            if self._episode is None or self._busy:
                raise ValueError("invalid_transition_boundary")
            if type(action_index) is not int or action_index <= self._index:
                raise ValueError("action_index_must_increase")
            self._index, self._busy = action_index, True
            self._cache, self._reason = None, "no_native_evaluation"
        try:
            yield
        except BaseException:
            self.invalidate()
            raise
        finally:
            with self._lock:
                self._busy = False

    def _seal(
        self, official: dict, feedback: dict | None = None, *, by_profile: dict | None = None
    ) -> None:
        # Break all references to mutable native data before any agent query.
        self._cache = json.loads(
            json.dumps(
                {"official": official, "feedback": feedback, "_by_profile": by_profile or {}},
                allow_nan=False,
            )
        )
        self._reason = "ok"

    def check(
        self, episode_id: str, action_index: int, *, profile: str = "native_status_v1"
    ) -> dict:
        started = perf_counter_ns()
        with self._lock:
            self._queries += 1
            status, reason = "checked", "ok"
            valid_args = (
                isinstance(episode_id, str) and type(action_index) is int and action_index >= 0
            )
            if not valid_args:
                status, reason = "unavailable", "invalid_request"
            elif self.max_queries is not None and self._queries > self.max_queries:
                status, reason = "budget_exhausted", "query_budget_exhausted"
            elif profile not in self.profiles:
                status, reason = "unsupported", "unsupported_profile"
            elif (
                self._episode is None or episode_id != self._episode or action_index != self._index
            ):
                status, reason = "stale", "episode_or_action_mismatch"
            elif self._busy:
                status, reason = "busy", "transition_in_progress"
            elif self._cache is None:
                status = "pending" if self._reason == "no_native_evaluation" else "unavailable"
                reason = self._reason
            elif (
                profile != "native_status_v1"
                and self._cache["feedback"] is None
                and not self._cache.get("_by_profile")
            ):
                status, reason = "unavailable", "semantic_evidence_unavailable"
            if (
                status == "checked"
                and profile != "native_status_v1"
                and self._cache.get("_by_profile")
            ):
                if self._cache["_by_profile"].get(profile) is None:
                    status, reason = "unavailable", "semantic_evidence_unavailable"
            payload = (
                copy.deepcopy(self._cache)
                if status == "checked"
                else {"official": None, "feedback": None}
            )
            choices = payload.pop("_by_profile", {})
            if choices:
                payload["feedback"] = choices.get(profile)
            if profile == "native_status_v1":
                payload["feedback"] = None
            reply = {
                "schema": SCHEMA,
                "benchmark": self.pack.benchmark,
                "task_id": self.task_id,
                "evidence_mode": self.evidence_mode,
                "pack_version": self.pack.version,
                "pack_sha256": self.pack.sha256,
                "episode_id": self._episode,
                "source_action_index": self._index,
                "profile": profile if profile in self.profiles else None,
                "status": status,
                "reason": reason,
                "query_count": self._queries,
                "query_budget": self.max_queries,
                **payload,
            }
            self.query_log.append(
                {"response": copy.deepcopy(reply), "elapsed_ns": perf_counter_ns() - started}
            )
            return reply

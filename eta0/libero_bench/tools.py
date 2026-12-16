"""Harness-neutral tool registration; policy is fixed by the host, not the agent."""

from __future__ import annotations

from jsonschema import Draft202012Validator

from .packs import resource_json
from .protocol import SCHEMA, CompletionProvider

_REPLY_VALIDATOR = Draft202012Validator(resource_json("schemas/completion.schema.json"))


class CompletionTool:
    name = "check_task_completion"

    def __init__(
        self,
        provider: CompletionProvider,
        *,
        profile: str = "native_status_v1",
        enabled: bool = True,
    ):
        self.provider, self.profile, self.enabled = provider, profile, enabled

    def definition(self) -> dict:
        return {
            "name": self.name,
            "description": (
                "Read controlled simulator completion evidence for the latest episode "
                "and action receipt. "
                "Does not execute actions. Pending, stale or unavailable is not failure. "
                "Recorded history is not proof of current geometry."
            ),
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "episode_id": {"type": "string", "minLength": 1},
                    "action_index": {"type": "integer", "minimum": 0},
                },
                "required": ["episode_id", "action_index"],
            },
        }

    def __call__(self, arguments: dict) -> dict:
        if not self.enabled:
            return {"schema": SCHEMA, "status": "disabled", "reason": "completion_queries_disabled"}
        if (
            not isinstance(arguments, dict)
            or set(arguments) != {"episode_id", "action_index"}
            or not isinstance(arguments["episode_id"], str)
            or not arguments["episode_id"]
            or type(arguments["action_index"]) is not int
            or arguments["action_index"] < 0
        ):
            return {"schema": SCHEMA, "status": "unavailable", "reason": "invalid_request"}
        try:
            result = self.provider.check(**arguments, profile=self.profile)
            if not _REPLY_VALIDATOR.is_valid(result):
                raise ValueError("invalid_provider_response")
            if result["status"] == "checked" and (
                result["episode_id"] != arguments["episode_id"]
                or result["source_action_index"] != arguments["action_index"]
                or result["profile"] != self.profile
            ):
                raise ValueError("uncorrelated_provider_response")
            return result
        except Exception:
            # A native or transport exception can contain private scene state.
            return {"schema": SCHEMA, "status": "unavailable", "reason": "provider_unavailable"}

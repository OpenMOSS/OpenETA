"""Versioned semantic packs. Maintainer evidence is never an agent tool result."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from importlib.resources import files
from pathlib import Path
from string import Formatter

from jsonschema import Draft202012Validator

BUNDLED_PACKS = {"libero": "full-v1"}


def render_public_template(text: str, context: dict | None = None) -> str:
    """Use standard Python formatting with flat, host-provided public names.

    No attribute/index access, conversions, format specs or unknown fields.
    This consumes public reset metadata, never private native scene state.
    """
    try:
        fields = set()
        for _, field, spec, conversion in Formatter().parse(text):
            if field is not None:
                if not field.isidentifier() or field.startswith("_") or spec or conversion:
                    raise ValueError()
                fields.add(field)
        context = {} if context is None else context
        if type(context) is not dict or set(context) != fields:
            raise ValueError()
        for key, value in context.items():
            if (
                type(value) is not str
                or not value.strip()
                or len(value) > 300
                or any(c in value for c in "{}<>\n\r")
            ):
                raise ValueError()
            if key in ("side", "target_side", "assigned_arm") and value not in ("left", "right"):
                raise ValueError()
        result = text.format_map(context)
        if any(c in result for c in "{}<>"):
            raise ValueError()
        return result
    except Exception:
        raise PackError("materialized_public_instruction_context_required") from None


class PackError(ValueError):
    """A sanitized pack or source-binding failure."""


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resource_json(path: str) -> dict:
    return json.loads(files(__package__).joinpath("data", path).read_text("utf-8"))


class TaskPack:
    def __init__(self, data: dict):
        schema = resource_json("schemas/task-pack.schema.json")
        if not Draft202012Validator(schema).is_valid(data):
            raise PackError("invalid_task_pack")
        self._data = copy.deepcopy(data)
        self._tasks = {t["task_id"]: t for t in data["tasks"]}
        self._sources = {s["id"]: s for s in data["upstream"]["sources"]}
        if len(self._tasks) != len(data["tasks"]) or len(self._sources) != len(
            data["upstream"]["sources"]
        ):
            raise PackError("duplicate_identity")
        for task in data["tasks"]:
            refs = task["source_refs"]
            if not set(refs) <= self._sources.keys():
                raise PackError("unknown_source_reference")
            if (
                not set(task["binding"].values()) <= set(refs)
                or task["instruction"]["original"]["source_ref"] not in refs
            ):
                raise PackError("unknown_binding_source")
            ids = [item["id"] for item in task["requirements"]]
            if len(set(ids)) != len(ids):
                raise PackError("duplicate_requirement_identity")
            goals = task.get("native_goals", [])
            goal_ids = [g["requirement_id"] for g in goals]
            if len(goal_ids) != len(set(goal_ids)) or not set(goal_ids) <= set(ids):
                raise PackError("invalid_goal_requirement_binding")
            if len({tuple(g["predicate"]) for g in goals}) != len(goals):
                raise PackError("duplicate_native_goal")
            for item in task["requirements"]:
                if not set(item["source_refs"]) <= set(refs):
                    raise PackError("unknown_requirement_source")
        self.sha256 = hashlib.sha256(
            json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    @property
    def benchmark(self) -> str:
        return self._data["benchmark"]

    @property
    def version(self) -> str:
        return self._data["version"]

    @property
    def pack_id(self) -> str:
        return self._data["pack_id"]

    @property
    def document(self) -> dict:
        return copy.deepcopy(self._data)

    def task(self, task_id: str) -> dict:
        try:
            return copy.deepcopy(self._tasks[task_id])
        except (KeyError, TypeError):
            raise PackError("unsupported_task") from None

    def instruction(
        self,
        task_id: str,
        mode: str = "original",
        *,
        allow_draft: bool = False,
        native_text: str | None = None,
        context_text: str | None = None,
        public_context: dict | None = None,
    ) -> str:
        if mode not in ("original", "revised"):
            raise PackError("unsupported_instruction_mode")
        entry = self.task(task_id)["instruction"][mode]
        if mode == "revised" and entry["review"] == "draft" and not allow_draft:
            raise PackError("draft_instruction_requires_opt_in")
        composition = self.task(task_id)["instruction"]["revised"].get("composition", "replace")
        if composition == "render_public_template" and mode == "revised":
            return render_public_template(entry["text"], public_context)
        dynamic = composition in ("append_native", "render_public_template")
        if dynamic:
            if (
                not isinstance(native_text, str)
                or not native_text.strip()
                or "<" in native_text
                or "{" in native_text
            ):
                raise PackError("materialized_native_instruction_required")
            if mode == "original":
                return native_text
            if entry.get("context_resolver") and not context_text:
                raise PackError("materialized_instruction_context_required")
            return (
                native_text.rstrip()
                + "\n\nTask clarification: "
                + entry["text"]
                + ("\n" + context_text if context_text else "")
            )
        return entry["text"]

    def source(self, source_id: str) -> dict:
        try:
            return copy.deepcopy(self._sources[source_id])
        except KeyError:
            raise PackError("unknown_source_reference") from None

    def source_path(self, root: Path, source_id: str) -> Path:
        path = (root / self.source(source_id)["path"]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise PackError("source_outside_checkout")
        return path

    def verify_sources(self, root: str | Path, task_id: str) -> None:
        """Check HEAD and task-specific file bytes, without modifying a checkout."""
        root = Path(root).resolve()
        try:
            result = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
            if result.stdout.strip() != self._data["upstream"]["revision"]:
                raise PackError("source_revision_mismatch")
            for ref in self.task(task_id)["source_refs"]:
                if digest(self.source_path(root, ref)) != self._sources[ref]["sha256"]:
                    raise PackError("source_hash_mismatch")
        except PackError:
            raise
        except Exception:
            raise PackError("source_verification_unavailable") from None


def load_pack(name_or_path: str | Path) -> TaskPack:
    try:
        if str(name_or_path) in BUNDLED_PACKS:
            data = resource_json(
                f"task_packs/{name_or_path}/{BUNDLED_PACKS[str(name_or_path)]}.json"
            )
        else:
            data = json.loads(Path(name_or_path).read_text("utf-8"))
        return TaskPack(data)
    except PackError:
        raise
    except Exception:
        raise PackError("task_pack_unavailable") from None

"""Materialize public native task identities once at reset, never during queries."""

from __future__ import annotations

import re

from .packs import PackError, TaskPack


def materialize_instruction(
    pack: TaskPack,
    task_id: str,
    mode: str,
    *,
    native_text: str | None = None,
    env=None,
    allow_draft: bool = False,
    public_context: dict | None = None,
) -> str:
    revised = pack.task(task_id)["instruction"]["revised"]
    context = None
    if mode == "revised" and revised.get("context_resolver"):
        if (
            revised["context_resolver"] != "robodojo_category_baskets_v1"
            or task_id != "classify_objects"
            or pack.benchmark != "robodojo"
        ):
            raise PackError("unsupported_instruction_context")
        try:
            parser = env.reward_manager.func_parser
            categories = []
            for prefix in ("cat0", "cat1", "cat2"):
                labels = parser.get_label_by_prefix(prefix)[0]
                if not labels:
                    raise ValueError()
                names = {parser.get_category_by_label(label, env_idx=0) for label in labels}
                if len(names) != 1:
                    raise ValueError()
                name = names.pop()
                if not isinstance(name, str) or not re.fullmatch(
                    r"[A-Za-z][A-Za-z0-9_ ]{0,79}", name
                ):
                    raise ValueError()
                categories.append(name.replace("_", " "))
            if len(set(categories)) != 3:
                raise ValueError()
            context = (
                "Episode category assignments: "
                + "; ".join(
                    category + " objects into the " + side + " basket"
                    for category, side in zip(categories, ("left", "middle", "right"), strict=False)
                )
                + "."
            )
        except Exception:
            raise PackError("instruction_context_unavailable") from None
    return pack.instruction(
        task_id,
        mode,
        allow_draft=allow_draft,
        native_text=native_text,
        context_text=context,
        public_context=public_context,
    )

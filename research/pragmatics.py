"""LIBERO-Pragmatics benchmark schema, audit checks, and deterministic zero-leakage SlotOracle."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

PRAGMATICS_SCHEMA = "libero-pragmatics-v1"
VALID_CATEGORIES = frozenset(
    {
        "ambiguous",
        "unambiguous_control",
        "cross_lingual_zh",
        "cross_lingual_ja",
        "colloquial_indirect",
        "recoverable_stall",
        "regression_guard",
    }
)
FORBIDDEN_LEAK_TOKENS = (
    "bddl",
    "native_success",
    "satisfied_in_last_evaluation",
    "requirement_id",
    "akita_black_bowl_",
    "porcelain_mug_",
    "white_yellow_mug_",
    "wooden_cabinet_",
    "flat_stove_",
)
DEFAULT_NEUTRAL_FALLBACK = (
    "I'm not sure what else to specify from that question; please ask specifically "
    "about which object or target location I mean."
)


@dataclass(frozen=True)
class PragmaticsCase:
    case_id: str
    suite: str
    task_id: int
    initial_index: int
    category: str
    user_prompt: str
    canonical_english: str
    visible_candidates: tuple[str, ...]
    valid_targets: tuple[str, ...]
    minimal_missing_slots: dict[str, dict]
    unique_resolved_target: str
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.case_id or not self.suite:
            raise ValueError("case_id and suite are required")
        if self.category not in VALID_CATEGORIES:
            raise ValueError(f"invalid category: {self.category}")
        if not self.user_prompt.strip() or not self.canonical_english.strip():
            raise ValueError(f"empty prompt in case {self.case_id}")
        if self.category == "ambiguous":
            if len(self.valid_targets) < 2:
                raise ValueError(
                    f"ambiguous case {self.case_id} must list >= 2 objectively valid targets"
                )
            if not self.minimal_missing_slots:
                raise ValueError(
                    f"ambiguous case {self.case_id} must specify minimal_missing_slots"
                )
        elif self.category == "unambiguous_control":
            if len(self.valid_targets) != 1:
                raise ValueError(
                    f"unambiguous_control case {self.case_id} must have exactly 1 valid target"
                )
            if self.minimal_missing_slots:
                raise ValueError(
                    f"unambiguous_control case {self.case_id} must have empty minimal_missing_slots"
                )
        for slot_name, slot_spec in self.minimal_missing_slots.items():
            answer = str(slot_spec.get("answer", "")).strip()
            keywords = slot_spec.get("keywords")
            subject_keywords = slot_spec.get("subject_keywords")
            if not answer or not isinstance(keywords, list) or not keywords:
                raise ValueError(f"slot {slot_name} in {self.case_id} needs answer and keywords")
            if subject_keywords is not None and (
                not isinstance(subject_keywords, list) or not subject_keywords
            ):
                raise ValueError(f"slot {slot_name} in {self.case_id} has invalid subject_keywords")
            lowered = answer.lower()
            for forbidden in FORBIDDEN_LEAK_TOKENS:
                if forbidden in lowered:
                    raise ValueError(
                        f"slot answer in {self.case_id}/{slot_name} "
                        f"leaks internal token: {forbidden}"
                    )


class PragmaticsManifest:
    """Frozen, hash-verified LIBERO-Pragmatics manifest."""

    def __init__(self, path: Path, digest: str, cases: dict[str, PragmaticsCase]):
        self.path = path
        self.digest = digest
        self.cases = cases

    def get(self, case_id: str) -> PragmaticsCase:
        if case_id not in self.cases:
            raise KeyError(f"unknown pragmatics case_id: {case_id}")
        return self.cases[case_id]

    def by_category(self, category: str) -> list[PragmaticsCase]:
        return [c for c in self.cases.values() if c.category == category]


def load_pragmatics_manifest(path: str | Path) -> PragmaticsManifest:
    manifest_path = Path(path).expanduser().resolve()
    raw = manifest_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    payload = json.loads(raw.decode("utf-8"))
    if payload.get("schema_version") != PRAGMATICS_SCHEMA:
        raise ValueError(f"unsupported pragmatics manifest schema: {payload.get('schema_version')}")
    cases: dict[str, PragmaticsCase] = {}
    for row in payload.get("cases", []):
        case = PragmaticsCase(
            case_id=row["case_id"],
            suite=row["suite"],
            task_id=int(row["task_id"]),
            initial_index=int(row["initial_index"]),
            category=row["category"],
            user_prompt=row["user_prompt"],
            canonical_english=row["canonical_english"],
            visible_candidates=tuple(row.get("visible_candidates", ())),
            valid_targets=tuple(row.get("valid_targets", ())),
            minimal_missing_slots=dict(row.get("minimal_missing_slots", {})),
            unique_resolved_target=row["unique_resolved_target"],
            notes=row.get("notes", ""),
        )
        if case.case_id in cases:
            raise ValueError(f"duplicate case_id: {case.case_id}")
        cases[case.case_id] = case
    if not cases:
        raise ValueError("pragmatics manifest contains zero cases")
    return PragmaticsManifest(manifest_path, digest, cases)


class SlotOracle:
    """Deterministic, zero-leakage simulated user answering ONLY pre-annotated intent slots.

    Never exposes simulator state, contact status, BDDL names, or native goal progress.
    """

    def __init__(self, case: PragmaticsCase):
        self.case = case
        self.history: list[dict] = []
        self.revealed_slots: set[str] = set()

    def _match_slots(self, question: str) -> list[str]:
        lowered = question.casefold()
        tokens = set(re.findall(r"[a-z0-9_]+", lowered))

        def _has_any(terms: list[str]) -> bool:
            for kw in terms:
                kw_low = kw.casefold()
                if " " in kw_low or any(ord(ch) > 127 for ch in kw_low):
                    if kw_low in lowered:
                        return True
                elif kw_low in tokens:
                    return True
            return False

        matched = []
        for slot_name, slot_spec in self.case.minimal_missing_slots.items():
            subjects = slot_spec.get("subject_keywords")
            if subjects and not _has_any(subjects):
                continue
            if _has_any(slot_spec["keywords"]):
                matched.append(slot_name)
        return matched

    def ask(self, question: str) -> str:
        question_clean = " ".join(str(question).split())
        over_clarification = len(self.case.minimal_missing_slots) == 0
        if over_clarification:
            answer = (
                "The instruction already specifies everything I want; please proceed with "
                "the original request."
            )
            record = {
                "turn": len(self.history) + 1,
                "question": question_clean,
                "matched_slots": [],
                "newly_revealed_slots": [],
                "answer": answer,
                "over_clarification": True,
                "leak_checked": True,
            }
            self.history.append(record)
            return answer

        matched = self._match_slots(question_clean)
        if not matched:
            answer = DEFAULT_NEUTRAL_FALLBACK
            newly_revealed = []
        else:
            newly_revealed = [s for s in matched if s not in self.revealed_slots]
            self.revealed_slots.update(matched)
            answer = " ".join(self.case.minimal_missing_slots[s]["answer"].strip() for s in matched)

        lowered_ans = answer.lower()
        leaked = any(tok in lowered_ans for tok in FORBIDDEN_LEAK_TOKENS)
        if leaked:
            raise RuntimeError("SlotOracle leak check failed")

        record = {
            "turn": len(self.history) + 1,
            "question": question_clean,
            "matched_slots": matched,
            "newly_revealed_slots": newly_revealed,
            "answer": answer,
            "over_clarification": False,
            "leak_checked": True,
        }
        self.history.append(record)
        return answer

    def summary(self) -> dict:
        required = sorted(self.case.minimal_missing_slots)
        revealed = sorted(self.revealed_slots)
        return {
            "case_id": self.case.case_id,
            "category": self.case.category,
            "turns": len(self.history),
            "required_slots": required,
            "revealed_slots": revealed,
            "all_required_resolved": set(required).issubset(self.revealed_slots),
            "over_clarification": bool(self.history) and not required,
            "history": list(self.history),
        }

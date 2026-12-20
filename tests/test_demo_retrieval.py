import json

import pytest

from eta0.request_harness import PROTOCOL, DemoLibrary, _goal_overlap, _goal_terms
from scripts import benchmark_demo_retrieval as benchmark


def library(tmp_path, rows):
    examples = [
        dict(
            row,
            initial_state_sha256=row["id"],
            success=True,
            reason="native_success",
            segments=[],
        )
        for row in rows
    ]
    path = tmp_path / "library.json"
    path.write_text(json.dumps(dict(protocol=PROTOCOL, version=1, examples=examples)))
    return DemoLibrary(path)


def test_longest_match_consumes_only_the_matched_span():
    assert _goal_terms("微波炉里的黄油") == {"microwave", "butter"}
    assert _goal_terms("微波炉和炉子，黄油和黄杯") == {
        "microwave",
        "stove",
        "butter",
        "yellow",
        "mug",
    }
    assert _goal_terms("番茄酱") == {"ketchup"}
    assert _goal_terms("番茄调味汁") == {"tomato", "sauce"}


@pytest.mark.parametrize(
    "query, distractor, expected",
    [
        ("微波炉", "turn on the stove", "close the door of the microwave"),
        ("打开柜子顶部的抽屉", "close the top drawer of the cabinet", "open the drawer"),
        ("拿黄油", "pick a yellow mug", "pick a stick of butter"),
        ("把沙拉酱放进篮子", "put ketchup in the basket", "put salad dressing in the basket"),
        ("拿起烧烤酱放进篮子", "put ketchup in the basket", "place BBQ sauce in the basket"),
        ("Shut the drawer", "open the drawer", "close the middle drawer of the cabinet"),
        ("打开抽屉", "close the drawer", "open the middle drawer of the wooden cabinet"),
        ("关火", "turn on the stove", "switch off the kitchen stove"),
    ],
)
def test_goal_ranking(tmp_path, query, distractor, expected):
    demos = library(tmp_path, [dict(id="a", goal=distractor), dict(id="b", goal=expected)])
    assert demos.candidates(query, "new")[0]["goal"] == expected


def test_opposite_actions_do_not_score_but_mixed_goals_can_match():
    close = _goal_terms("close the drawer")
    assert not _goal_overlap(close, _goal_terms("open the drawer"))
    assert _goal_overlap(close, _goal_terms("open the drawer and close it")) > 0
    assert not _goal_overlap(_goal_terms("turn on the stove"), _goal_terms("turn off the stove"))


def test_shortlist_excludes_state_before_ties_and_fallback(tmp_path):
    rows = [
        dict(id=f"{suite}-{n}", suite=suite, goal="pick up the cup")
        for suite in ("b", "a")
        for n in reversed(range(6))
    ]
    demos = library(tmp_path, rows)
    hits = demos.candidates("拿杯子", "a-0")
    assert [h["id"] for h in hits] == ["a-1", "a-2", "a-3", "a-4", "a-5", "b-0", "b-1", "b-2"]
    assert all(set(h) == {"id", "goal", "segments"} for h in hits)
    fallback = demos.candidates("unseen", "a-0")
    assert [h["id"] for h in fallback] == ["a-1", "b-0", "a-2", "b-1", "a-3", "b-2", "a-4", "b-3"]


def test_benchmark_covers_catalog_and_matches_harness(tmp_path):
    rows = benchmark.catalog()
    demos = library(tmp_path, rows)
    assert len(rows) == 40
    seen = set()
    for split in ("dev", "test"):
        cases = list(benchmark.queries(split))
        assert len(cases) == 80
        assert {(lang, key) for lang, key, _ in cases} == {
            (lang, row["id"]) for row in rows for lang in ("zh", "en")
        }
        for _, _, query in cases:
            assert query and query not in seen
            seen.add(query)
            ranked = benchmark.ranking(rows, query, _goal_terms, _goal_overlap)
            assert ranked[:8] == [h["id"] for h in demos.candidates(query, "new")]


def test_mrr_uses_full_ranks():
    assert benchmark.metrics([1, 3, 8, 10]) == (0.25, 0.5, 0.75, (1 + 1 / 3 + 1 / 8 + 0.1) / 4)

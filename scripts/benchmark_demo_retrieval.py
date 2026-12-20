"""Offline retrieval over the bundled LIBERO catalog. Run as a module from the repo root."""

import argparse
import csv
import re
from pathlib import Path
from statistics import mean

from deploy.first_run import load_catalog
from eta0.request_harness import _goal_overlap, _goal_terms, _stratified_sample

# Freeze the tokenizer from 0c85066 so alias changes cannot improve the baseline.
OLD_STOPWORDS = set("the a an of to in on at and with for from into onto please".split())
OLD_ALIASES = {
    "抽屉": "drawer",
    "柜": "cabinet",
    "中间": "middle",
    "顶": "top",
    "最上": "top",
    "底": "bottom",
    "最下": "bottom",
    "碗": "bowl",
    "杯": "mug cup",
    "盘": "plate",
    "炉": "stove",
    "摩卡壶": "moka pot",
    "壶": "pot moka",
    "微波炉": "microwave",
    "篮": "basket",
    "打开": "open",
    "关": "close",
    "放": "put place",
    "拿": "pick",
    "抓": "pick",
    "捡": "pick",
    "黄油": "butter",
    "汤": "soup",
    "番茄": "tomato ketchup",
    "奶酪": "cheese",
    "牛奶": "milk",
    "橙汁": "orange juice",
    "巧克力": "chocolate",
    "布丁": "pudding",
    "酒": "wine",
    "书": "book",
    "架": "rack caddy",
    "盒": "box",
    "左": "left",
    "右": "right",
    "黑": "black",
    "白": "white",
    "红": "red",
    "黄": "yellow",
}
OLD_PATTERN = re.compile("|".join(sorted(OLD_ALIASES, key=len, reverse=True)))
ENTITIES = set(
    "drawer cabinet bowl mug plate stove moka pot microwave basket soup cheese dressing "
    "sauce ketchup butter milk juice pudding wine book rack caddy ramekin cookie table "
    "tomato bbq alphabet chocolate cream orange".split()
)


def baseline(text, *, longest=False):
    text = text.casefold()
    terms = set(re.findall("[a-z0-9]+", text)) - OLD_STOPWORDS
    matches = OLD_PATTERN.findall(text) if longest else (k for k in OLD_ALIASES if k in text)
    for key in matches:
        terms.update(OLD_ALIASES[key].split())
    return terms


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def entity_jaccard(a, b):
    def weight(terms):
        return len(terms) + len(terms & ENTITIES)

    return weight(a & b) / max(1, weight(a | b))


def catalog():
    return [dict(t, id=f"{t['suite']}-{t['task']:02d}-00") for t in load_catalog()]


def queries(split):
    with Path(__file__).with_name("demo_queries.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] == split:
                target = f"{row['suite']}-{int(row['task']):02d}-00"
                for lang in ("zh", "en"):
                    yield lang, target, row[lang]


def ranking(rows, query, tokenize, score):
    # Continue the same ordering beyond the eight-item shortlist for uncensored MRR.
    words = tokenize(query)
    scores = {r["id"]: score(words, tokenize(r["goal"])) for r in rows}
    if not any(scores.values()):
        return [r["id"] for r in _stratified_sample(rows, limit=len(rows))]
    return sorted(scores, key=lambda key: (-scores[key], key))


def metrics(ranks):
    recall = [mean(r <= k for r in ranks) for k in (1, 3, 8)]
    return (*recall, mean(1 / r for r in ranks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args()
    rows = catalog()
    cases = list(queries(args.split))
    print(f"{args.split}: {len(cases)} queries, {len(rows)} goals")
    print("method       lang    R@1    R@3    R@8    MRR")
    for label, tokenize, score in (
        ("baseline", baseline, jaccard),
        ("longest", lambda text: baseline(text, longest=True), jaccard),
        ("aliases", _goal_terms, jaccard),
        ("entities", _goal_terms, entity_jaccard),
        ("harness", _goal_terms, _goal_overlap),
    ):
        ranks = {"zh": [], "en": []}
        for lang, target, query in cases:
            ids = ranking(rows, query, tokenize, score)
            ranks[lang].append(ids.index(target) + 1)
        ranks["all"] = ranks["zh"] + ranks["en"]
        for lang, values in ranks.items():
            scores = " ".join(f"{x:.4f}" for x in metrics(values))
            print(f"{label:12} {lang:4} {scores}")


if __name__ == "__main__":
    main()

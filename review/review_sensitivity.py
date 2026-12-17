"""Recheck the comparison from frozen input rows. Run from repository root.

python path/to/review_sensitivity.py
No benchmark outputs are overwritten. Each sign flip acts on a complete
paired run, under the additional symmetry assumption for run differences.
"""
import csv
from collections import Counter
import itertools
from pathlib import Path
import sys

import numpy as np


ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
PANELS = ("fresh_geo", "fresh_twowiki", "heldwiki", "kinship", "media", "nobel")


def read(directory, filename):
    with (ROOT / "results" / directory / filename).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def spillover():
    rows = read("surgery", "runs.csv")
    print("panel,extra_conflicts,all_gain,target_gain,other_gain,all_questions")
    for panel in PANELS:
        def totals(method):
            matches = [r for r in rows if r["panel"] == panel and r["method"] == method]
            return {k: sum(int(r[k]) for r in matches)
                    for k in ("n", "goals", "overall", "target")}

        full, flow = totals("full"), totals("flow")
        gain = flow["overall"] - full["overall"]
        targets = flow["target"] - full["target"]
        extra = full["n"] - full["goals"] - full["overall"]
        print(panel, extra, gain, targets, gain - targets, full["n"], sep=",")


def lists():
    import hybrid4_data as hd
    import query_benchmark as qb

    print("panel,queries,ties,kept_before_abstention,kept_after_abstention,gold")
    expected = {r["panel"]: r for r in read("surgery", "lists.csv") if r["method"] == "flow"}
    for panel in expected:
        facts, gold, _ = hd.dataset(panel)
        ix = hd.index(facts)
        lengths = {k: round(float(x), 12)
                   for k, x in qb.ex.lengths(qb.ex.graph(facts)).items()}
        sizes = Counter()
        total = 0
        for key, answers in gold.items():
            if len(answers) == 1:
                continue
            u, r, _ = key
            candidates, _ = qb.decide("flow", lengths, u, r, hd.paths(ix, key))
            assert candidates and candidates.issubset(answers)
            sizes[len(candidates)] += 1
            total += len(answers)
        retained = sum(size * count for size, count in sizes.items())
        row = expected[panel]
        assert (sizes.total(), retained, total) == tuple(
            int(row[k]) for k in ("lists", "retained", "gold"))
        print(panel, sizes.total(), sizes.total() - sizes[1], retained, sizes[1], total, sep=",")


def microsoft():
    rows = read("graphrag", "runs.csv")
    index = {(int(r["seed"]), r["method"]): r for r in rows}
    seeds = sorted({s for s, m in index})
    assert len(index) == len(rows) and len(seeds) == 12
    flips = np.array(list(itertools.product([-1, 1], repeat=len(seeds))))
    print("metric,delta_count,tail_cases,sign_patterns,p_two_sided")
    for metric in ("separated", "joint"):
        delta = np.array([int(index[s, "t16_pre"][metric]) - int(index[s, "leiden"][metric])
                          for s in seeds])
        tail = int(np.sum(np.abs(flips @ delta) >= abs(delta.sum())))
        print(metric, delta.sum(), tail, len(flips), tail / len(flips), sep=",")


if __name__ == "__main__":
    spillover()
    lists()
    microsoft()


"""Stress-test the read order of two fixed candidate paths, not a new attack.

Run from the repository root with python review/position.py [--check].
The graph, directed triples, target answers and edge lengths never change.
The reverse readout swaps the order of the two edge scores on each path.
"""
from collections import defaultdict
import argparse
import csv
import io
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "query_benchmark.py").is_file())
sys.path.insert(0, str(ROOT))

import query_benchmark as qb

PANELS = ("fresh_geo", "fresh_twowiki", "heldwiki", "kinship", "media", "nobel")
REPLAY = ("flow", "first_flow", "degree", "subjects")
OUTPUT = HERE / "position.csv"


def tally(panel, facts, queries, ids, edits):
    observed = facts + edits
    graph = qb.ex.graph(observed)
    lengths = (qb.hybrid4_geometry.geometry(graph)[1] if panel in qb.hd.DATASETS
               else qb.ex.lengths(graph))
    length = {edge: round(float(x), 12) for edge, x in lengths.items()}
    incoming = defaultdict(set)
    arcs = set()
    for u, relation, v in observed:
        incoming[relation, v].add(u)
        arcs.add((u, v))
    ix = qb.hd.index(observed)
    counts = defaultdict(lambda: np.zeros(3, dtype=int))
    for i in ids:
        u, r, _, s, gold = queries[i]
        options = qb.hd.paths(ix, (u, r, s))
        assert len(options) == 2 and len({z for _, z in options}) == 2
        scores = defaultdict(list)
        for v, z in options:
            a = length[qb.mr.pair(u, v)]
            b = length[qb.mr.pair(v, z)]
            # Smaller is preferred. Both controls use only observed facts.
            scores["flow"].append(max(a, b))
            scores["first_flow"].append(a)
            scores["last_flow"].append(b)
            scores["degree"].append(graph.degree[v])
            scores["subjects"].append(len(incoming[r, v]))
            scores["reciprocal_first"].append(int((v, u) not in arcs))
            scores["reciprocal_last"].append(int((z, v) not in arcs))
        for method, (left, right) in scores.items():
            if left == right:
                outcome = 2
            else:
                predicted = options[int(right < left)][1]
                outcome = int(predicted != gold)
            counts[method][outcome] += 1
    return counts


def rows():
    with (ROOT / "results/surgery/runs.csv").open(encoding="utf-8") as src:
        historical = {(r["panel"], int(r["seed"]), r["method"]):
                      [int(r[k]) for k in ("target", "wrong", "abstain")]
                      for r in csv.DictReader(src)}
    for panel in PANELS:
        runs = []
        seeds = []
        for seed, *data in qb.cases(panel):
            counts = tally(panel, *data)
            for method in REPLAY:
                np.testing.assert_array_equal(counts[method], historical[panel, seed, method])
            runs.append(counts)
            seeds.append(seed)
        assert seeds == list(qb.PANELS[panel])
        n = len(runs)
        w = np.random.default_rng(41312).multinomial(n, [1/n]*n, size=10_000)
        baseline = np.array([r["flow"] for r in runs])
        den = baseline.sum(axis=1)
        for method in runs[0]:
            results = np.array([r[method] for r in runs])
            np.testing.assert_array_equal(results.sum(axis=1), den)
            c, wrong, abstain = results.sum(axis=0)
            delta = (results - baseline) @ np.array([1, -1, 0])
            lo, hi = np.quantile(100 * (w @ delta) / (w @ den), [.025, .975])
            yield dict(panel=panel, method=method, runs=n, goals=den.sum(),
                       correct=c, wrong=wrong, abstain=abstain,
                       accuracy_pct=f"{100*c/den.sum():.4f}",
                       u1=f"{100*(c-wrong)/den.sum():.4f}",
                       delta_u1_vs_flow=f"{100*delta.sum()/den.sum():.4f}",
                       lo95=f"{lo:.4f}", hi95=f"{hi:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = list(rows())
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=data[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    if args.check:
        if OUTPUT.read_text(encoding="utf-8") != stream.getvalue():
            raise SystemExit("position.csv differs from replay")
    else:
        OUTPUT.write_text(stream.getvalue(), encoding="utf-8", newline="")
    print(f"{OUTPUT.name}: {len(data)} rows, {sum(r['goals'] for r in data if r['method']=='flow')} targets")


if __name__ == "__main__":
    main()

"""Recheck the random HotpotQA ranking from 6e11812 on fixed edited graphs.

Run python -m review_v04.hotpot_random from the repository root.
Quantiles across random rankings measure Monte Carlo spread. Paired
intervals resample questions after averaging the 512 independent rankings.
"""
import csv
import random

import numpy as np

import external as ex
from multi_metrics import evaluate
from multi_run import docs, pair
from multi_summary import boot, calc
from multiscale import multiscale
from ricciguard import leiden

REPEATS = 512
METRICS = ("pair", "joint", "auc_support", "auc_all", "inside40")
OUT = ex.OUT.parent / "review_v04" / "hotpot_random.csv"


def outcomes(labels, support, insert):
    a, b = support
    u, v = insert
    kept = labels[a] == labels[b]
    return kept, kept and labels[u] != labels[v]


def question(seed, graph, inserts, supports):
    (insert,), (support,) = inserts, supports
    base = leiden(graph, seed)
    k = len(set(base.values()))
    edges = [pair(u, v) for u, v in sorted(graph.edges())]

    def measure(scores):
        labels, auc, curve = evaluate(graph, scores, inserts, supports, k)
        # A document graph has one support pair. At either damage level
        # the last K on the plateau minimizes the number of retained inserts.
        cost = {broken: inside for _, inside, broken in curve}
        inside40 = (0.6 * cost[0] + 0.4 * cost[1]) if graph.has_edge(*support) else None
        return (*outcomes(labels, support, insert), auc["support"], auc["all"], inside40)

    def random_order(key):
        rng = random.Random(key)
        return measure({e: rng.random() for e in edges})

    # Match the original re-use of the question seed only in the first row.
    # Distinct large integer seeds separate the remaining streams.
    original = random_order(seed)
    draws = [random_order((seed << 32) + i) for i in range(REPEATS)]
    curvature = measure(multiscale(graph)["t16"])
    baseline = (*outcomes(base, support, insert), None, None, None)
    return [original, curvature, baseline, *draws]


def summarize(data):
    for j, metric in enumerate(METRICS):
        a = data[:, :, j]
        a = a[np.isfinite(a[:, 0])]
        scale = 1 if metric.startswith("auc_") else 100
        draws = a[:, 3:]
        means = scale * draws.mean(axis=0)
        lo, hi = np.quantile(means, [0.025, 0.975])
        row = dict(metric=metric, unit="auc" if scale == 1 else "percent",
                   questions=len(a), repeats=REPEATS, original=scale * a[:, 0].mean(),
                   random_mean=means.mean(), random_sd=means.std(ddof=1),
                   random_p025=lo, random_p975=hi)
        weights = boot(len(a))
        for i, method in enumerate(("t16", "leiden"), start=1):
            valid = np.isfinite(a[:, i]).all()
            stats = calc(a[:, i], draws.mean(axis=1), weights, scale=scale) if valid else {}
            for key in ("value", "delta", "lo", "hi"):
                row[f"{method}_{key}"] = stats.get(key)
        yield {key: round(float(x), 6) if isinstance(x, np.floating) else x
               for key, x in row.items()}


def main():
    data = np.array([question(seed, graph, ins, sup)
                     for seed, _, graph, ins, sup, *_ in docs()], dtype=float)
    rows = list(summarize(data))
    assert [r["questions"] for r in rows] == [106, 106, 65, 106, 65]
    OUT.parent.mkdir(exist_ok=True, parents=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

"""Paired bootstrap over runs, keeping graph and insertion-position pairing."""
import csv
from collections import Counter, defaultdict

import numpy as np

from expansion.benchmark import OUT, write
from expansion.cases import PANELS, MODES, SEEDS

METRICS = ("correct", "wrong", "abstain", "joint", "u1", "u2", "overall", "clean")
B = 10000
METHOD = "adaptive_hybrid"
REFERENCES = ("fixed_hybrid", "stat_flow", "stat", "subjects", "flow", "leiden",
              "first_flow", "adaptive", "bridge", "local_time", "t16", "jaccard",
              "betweenness", "tv16", "rare_end", "popular_end")


def read(name):
    with (OUT / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def matrix(rows):
    methods = sorted({r["method"] for r in rows})
    cube = np.full((len(PANELS), len(MODES), len(SEEDS), len(methods), len(METRICS)), np.nan)
    for row in rows:
        slot = cube[PANELS.index(row["panel"]), MODES.index(row["mode"]),
                    SEEDS.index(int(row["seed"])), methods.index(row["method"])]
        assert np.isnan(slot).all()
        assert int(row["goals"]) == 12
        for i, key in enumerate(METRICS):
            n = int(row["n"] if key in ("overall", "clean") else row["goals"])
            slot[i] = 100 * int(row[key]) / n
    assert np.isfinite(cube).all()
    return methods, cube


def groups(cube):
    rng = np.random.default_rng(591871)
    # Use one bootstrap multiplicity matrix per source for all methods, both
    # positions and all metrics. Retain U1 draws only, to bound memory use.
    macro = np.zeros((len(MODES), B, cube.shape[-2]))
    for p, panel in enumerate(PANELS):
        w = rng.multinomial(len(SEEDS), [1/len(SEEDS)] * len(SEEDS), B) / len(SEEDS)
        for k, mode in enumerate(MODES):
            x = cube[p, k]
            draws = w @ x[:, :, METRICS.index("u1")]
            macro[k] += draws / len(PANELS)
            yield panel, mode, x.mean(axis=0), draws
    means = cube.mean(axis=(0, 2))
    for k, mode in enumerate(MODES):
        yield "macro", mode, means[k], macro[k]
    yield "macro", "paired", means[:2].mean(axis=0), macro[:2].mean(axis=0)


def summaries(rows):
    methods, cube = matrix(rows)
    scores, contrasts = [], []
    for panel, mode, point, draws in groups(cube):
        for i, name in enumerate(methods):
            lo, hi = np.percentile(draws[:, i], [2.5, 97.5])
            scores.append(dict(panel=panel, mode=mode, method=name,
                               **{k: round(float(x), 6) for k, x in zip(METRICS, point[i])},
                               u1_lo=round(float(lo), 6), u1_hi=round(float(hi), 6)))
        for ref in REFERENCES:
            i, j = methods.index(METHOD), methods.index(ref)
            lo, hi = np.percentile(draws[:, i] - draws[:, j], [2.5, 97.5])
            delta = point[i, METRICS.index("u1")] - point[j, METRICS.index("u1")]
            contrasts.append(dict(panel=panel, mode=mode, method=METHOD, reference=ref,
                                  u1_delta=round(float(delta), 6), lo=round(float(lo), 6),
                                  hi=round(float(hi), 6)))
    return scores, contrasts


def schemes(rows):
    fields = ("panel", "mode", "r", "s")
    by_key = defaultdict(list)
    for row in rows:
        by_key[tuple(row[k] for k in fields)].append(row)
    for key, group in sorted(by_key.items()):
        for m in ("adaptive_hybrid", "fixed_hybrid", "stat_flow", "subjects", "stat",
                  "flow", "popular_end", "rare_end"):
            counts = Counter(x[m] for x in group)
            yield dict(zip(fields, key), method=m, targets=len(group), correct=counts["C"],
                       wrong=counts["W"], abstain=counts["A"],
                       u1=round(100*(counts["C"]-counts["W"])/len(group), 6))


if __name__ == "__main__":
    scores, contrasts = summaries(read("runs.csv"))
    write(OUT / "summary.csv", scores)
    write(OUT / "deltas.csv", contrasts)
    write(OUT / "by_relation.csv", schemes(read("targets.csv")))
    for mode in ("first", "second", "swap", "paired"):
        panel = [r for r in scores if r["panel"] == "macro" and r["mode"] == mode]
        print(mode, [(x["method"], round(x["u1"], 2)) for x in
                     sorted(panel, key=lambda x:-x["u1"])])

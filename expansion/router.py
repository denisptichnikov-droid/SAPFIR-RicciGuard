"""Source-held-out check of the conflict router, separate from the original pilot."""
import argparse

import numpy as np

from expansion.benchmark import OUT, evaluate, write
from expansion.cases import PANELS, WEBKB, MODES, SEEDS
from expansion.models import predictions
from expansion.summary import METRICS, B

EXPERTS = ("adaptive", "t1", "t4", "t16", "jaccard", "tv16", "betweenness",
           "flow", "popular_end", "rare_end", "stat")
METHODS = ("subjects", "stat", "leiden", "adaptive_hybrid", "adaptive",
           *("route_" + e for e in EXPERTS))


def route(candidates, method, choices):
    shared = len({v for v, _ in candidates}) == 1
    return choices[method if shared else "subjects"]


def routed(key, candidates, model):
    choices = predictions(key, candidates, model)
    return dict(choices, **{"route_"+e: route(candidates, e, choices) for e in EXPERTS})


def check(rows):
    by_method = {r["method"]: r for r in rows}
    for r in rows:
        if not r["method"].startswith("route_"):
            continue
        ref = r["method"][6:] if r["mode"] == "second" else "subjects"
        for k in ("correct", "wrong", "abstain", "joint"):
            assert r[k] == by_method[ref][k], (k, r)


def summarize(rows, sources):
    """Fixed weighting of sources, scenarios and runs, regardless of target count."""
    rng = np.random.default_rng(907431)
    by_key = {(r["panel"], r["mode"], r["seed"], r["method"]): r for r in rows}
    assert len(by_key) == len(rows) == len(sources) * len(MODES) * len(SEEDS) * len(METHODS)
    points, draws = {}, {}
    idx = METHODS.index("route_adaptive")
    for p in sources:
        weights = rng.multinomial(len(SEEDS), [1/len(SEEDS)] * len(SEEDS), B) / len(SEEDS)
        for mode in MODES:
            values = np.empty((len(SEEDS), len(METHODS), len(METRICS)))
            for i, seed in enumerate(SEEDS):
                for j, name in enumerate(METHODS):
                    r = by_key[p, mode, seed, name]
                    for k, metric in enumerate(METRICS):
                        n = r["n"] if metric in ("clean", "overall") else r["goals"]
                        values[i, j, k] = 100*r[metric]/n
            points[p, mode] = values.mean(axis=0)
            draws[p, mode] = weights @ values[:, :, METRICS.index("u1")]
    for store in (points, draws):
        for p in sources:
            store[p, "paired"] = (store[p, "first"] + store[p, "second"])/2
        for mode in (*MODES, "paired"):
            store["macro", mode] = np.mean([store[p, mode] for p in sources], axis=0)
    for (p, mode), scores in points.items():
        dist = draws[p, mode]
        for j, m in enumerate(METHODS):
            delta = dist[:, idx] - dist[:, j]
            lo, hi = np.percentile(delta, [2.5, 97.5])
            change = scores[idx, METRICS.index("u1")] - scores[j, METRICS.index("u1")]
            yield dict(panel=p, mode=mode, method=m,
                       **{k: round(float(x), 6) for k, x in zip(METRICS, scores[j])},
                       route_adaptive_minus_method=round(float(change), 6),
                       lo=round(float(lo), 6), hi=round(float(hi), 6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true", help="reuse the four pilot graphs")
    args = parser.parse_args()
    sources = PANELS if args.development else WEBKB
    suffix = "dev" if args.development else "webkb"
    rows = []
    OUT.mkdir(exist_ok=True, parents=True)
    for p in sources:
        for seed in SEEDS:
            for mode in MODES:
                batch, _ = evaluate(p, seed, mode, predict=routed)
                check(batch)
                rows.extend(row for row in batch if row["method"] in METHODS)
        print(p, "completed", flush=True)
    write(OUT / f"router_{suffix}_runs.csv", rows)
    write(OUT / f"router_{suffix}.csv", summarize(rows, sources))


if __name__ == "__main__":
    main()

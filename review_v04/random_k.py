"""Pair each of 32 random cut orders with both observed K values on edited 2Wiki.

Run python -m review_v04.random_k after python -m review_v04.prefilter.
Leiden and the 5% flow prefilter supply group counts only. All cuts use
the same unfiltered edited graph, as does the two-hop query evaluator.
"""
import csv
import random
from statistics import mean

import external as ex
from multi_run import chain_cases
from multi_summary import boot, calc
import ricciguard as rg

OUT = ex.OUT.parent / "review_v04"
PERMUTATIONS = 32


def controls():
    with (OUT / "prefilter_runs.csv").open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if r["dataset"] == "twowiki" and r["method"] == "flow"
                and float(r["q"]) == 0.05 and r["scope"] == "edited_targets"]
    assert sorted(int(r["seed"]) for r in rows) == list(ex.SEEDS)
    return {int(r["seed"]): r for r in rows}


def correct(graph, scores, ks, predict, targets, method):
    counts = {}
    for label, k in ks.items():
        answers = predict(rg.cut(graph, scores, k), True)
        counts[f"{method}_{label}_targets"] = sum(answers[i] == "C" for i in targets)
        counts[f"{method}_{label}_all"] = answers.count("C")
    return counts


def runs():
    recorded = controls()
    n_all = len(ex.wiki()[1])
    for seed, _, graph, _, _, targets, predict, _ in chain_cases("twowiki"):
        ref = recorded[seed]
        ks = {key: int(ref["k_" + key]) for key in ("leiden", "hybrid")}
        scores = ex.lengths(graph)
        flow = correct(graph, scores, ks, predict, targets, "flow")
        assert flow["flow_hybrid_targets"] == int(ref["matched_k"])
        for i in range(PERMUTATIONS):
            shuffle_seed = 1_000_000 + seed * PERMUTATIONS + i
            order = sorted(scores)
            random.Random(shuffle_seed).shuffle(order)
            ranks = {e: rank for rank, e in enumerate(reversed(order))}
            random_cut = correct(graph, ranks, ks, predict, targets, "random")
            yield dict(seed=seed, permutation=i, shuffle_seed=shuffle_seed,
                       k_leiden=ks["leiden"], k_hybrid=ks["hybrid"],
                       n_targets=len(targets), n_all=n_all, **flow, **random_cut)


def summarize(rows):
    # Average within each edit seed before resampling the 16 paired runs.
    # The repeated flow counts are deterministic for a given edit seed.
    groups = [[r for r in rows if r["seed"] == seed] for seed in ex.SEEDS]
    for group in groups:
        assert sorted(r["permutation"] for r in group) == list(range(PERMUTATIONS))
    weights = boot(len(groups))
    for scope in ("targets", "all"):
        n = [group[0]["n_" + scope] for group in groups]
        values = {key: [mean(r[f"{key}_{scope}"] for r in group) for group in groups]
                  for key in ("flow_leiden", "flow_hybrid", "random_leiden", "random_hybrid")}
        for left, right in (("random_hybrid", "random_leiden"), ("flow_hybrid", "flow_leiden"),
                            ("flow_leiden", "random_leiden"), ("flow_hybrid", "random_hybrid")):
            stats = calc(values[left], values[right], weights, n)
            yield dict(scope=scope, seeds=len(groups), permutations=PERMUTATIONS, n=sum(n),
                       left=left, right=right, left_pct=round(float(stats["value"]), 6),
                       right_pct=round(float(stats["reference_value"]), 6),
                       **{f"{k}_pp": round(float(stats[k]), 6) for k in ("delta", "lo", "hi")})


def main():
    rows = list(runs())
    for filename, data in (("random_k_runs.csv", rows), ("random_k_summary.csv", list(summarize(rows)))):
        with (OUT / filename).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    main()

"""Hold the query and eligible paths fixed. The same scores serve both access policies."""
from collections import Counter
import csv
import argparse
from pathlib import Path
import sys
import itertools

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from access import PANELS, qb, ms, table, saved

METHODS = ("full", "flow", "first_flow", "t1", "t16", "tv16", "jaccard", "common",
           "betweenness", "degree", "subjects", "reciprocal")


def decide(method, costs, u, r, available):
    if method == "reciprocal":
        supported = {end for v, end in available if (v, u) in costs}
        return supported or {end for _, end in available}
    return qb.decide(method, costs, u, r, available)[0]


def run(panel, reference, control):
    for seed, facts, queries, ids, edits in qb.cases(panel):
        observed = facts+edits
        h = qb.ex.graph(observed)
        ix = qb.hd.index(observed)
        scores = qb.scores(panel, h, observed)
        scores["reciprocal"] = {(a, b) for a, _, b in observed}
        for access, part in (("all", None), ("leiden", qb.rg.leiden(h, seed))):
            methods = {m: Counter() for m in METHODS}
            ambiguous = 0
            for i in ids:
                u, r, _, s, gold = queries[i]
                available = [(v, z) for v, z in qb.hd.paths(ix, (u, r, s))
                             if part is None or part[u] == part[v] == part[z]]
                ambiguous += len({z for _, z in available}) > 1
                for m, counts in methods.items():
                    answers = decide(m, scores[m], u, r, available)
                    counts["c" if answers == {gold} else "w" if len(answers) == 1 else "a"] += 1
            base = methods["full"]
            for m, counts in methods.items():
                c, w, a = (counts[k] for k in "cwa")
                if c+w+a != len(ids) or c < base["c"] or w < base["w"] or not 0 <= base["a"]-a <= ambiguous:
                    raise ValueError("the candidate-set bound failed")
                if access == "all" and m != "reciprocal":
                    row = reference[panel, seed, m]
                    if (c,w,a) != tuple(int(row[k]) for k in ("target","wrong","abstain")):
                        raise ValueError("mismatch with prior full-access results")
                if m in ("full","flow"):
                    row = control[panel, seed, access, "plain" if m == "full" else "flow"]
                    if (c,w,a) != tuple(int(row[k]) for k in ("target","wrong","abstain")):
                        raise ValueError("access reproduction mismatch")
                yield dict(panel=panel, seed=seed, access=access, method=m,
                           goals=len(ids), conflicts=ambiguous, correct=c,
                           wrong=w, abstain=a, u1=c-w, u2=c-2*w)


def sign_p(differences):
    # Sensitivity only, assumes independent symmetric run differences under the null.
    nz = [d for d in differences if d]
    flips = np.array(list(itertools.product((-1, 1), repeat=len(nz))), dtype=int)
    return float(np.mean(abs(flips @ np.array(nz, dtype=int)) >= abs(sum(nz))))


def summarize(rows):
    for panel in PANELS:
        for access in ("all", "leiden"):
            data = [r for r in rows if r["panel"] == panel and r["access"] == access]
            sample = {m: [r for r in data if r["method"] == m] for m in METHODS}
            seeds = list(qb.PANELS[panel])
            if any([r["seed"] for r in group] != seeds for group in sample.values()):
                raise ValueError("unmatched runs")
            weights = ms.boot(len(seeds))
            den = [r["goals"] for r in sample["flow"]]
            flow = [r["u1"] for r in sample["flow"]]
            for m, group in sample.items():
                ys = [r["u1"] for r in group]
                stats = ms.calc(flow, ys, weights, den)
                p = sign_p([x-y for x, y in zip(flow, ys, strict=True)])
                yield dict(panel=panel, access=access, method=m, runs=len(seeds),
                           **{k:sum(r[k] for r in group) for k in ("goals","conflicts","correct","wrong","abstain")},
                           u1=f"{stats['reference_value']:.6f}",
                           u2=f"{100*sum(r['u2'] for r in group)/sum(den):.6f}",
                           flow_minus_rule=f"{stats['delta']:.6f}", lo=f"{stats['lo']:.6f}",
                           hi=f"{stats['hi']:.6f}", sign_p=f"{p:.8f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    with (HERE/"access_runs.csv").open(encoding="utf-8") as src:
        control = {(r["panel"], int(r["seed"]), r["access"], r["rule"]): r for r in csv.DictReader(src)}
    data = []
    baseline = saved("surgery")
    for panel in PANELS:
        data.extend(run(panel, baseline, control))
        print(panel, flush=True)
    table(data, "race_runs.csv", args.check)
    table(list(summarize(data)), "race.csv", args.check)

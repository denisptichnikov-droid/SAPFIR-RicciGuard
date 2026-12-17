"""Exploratory follow-up. Split a fixed audit budget across disjoint edge types."""
import argparse
import csv
import gzip
from collections import defaultdict
from statistics import mean

import networkx as nx
import numpy as np
from scipy.stats import rankdata

from green_benchmark import SOURCES, OUT, draw, musique, save
from green_guard import pair, scores

FAMILIES = ("shortcut", "triangle", "paired", "bridge", "leaf", "mixed")


def allocate(sizes, budget):
    """Equal expected slots, redistributing surplus from exhausted classes."""
    if not 0 <= budget <= sum(sizes):
        raise ValueError("budget outside available range")
    order = sorted(range(len(sizes)), key=lambda i: sizes[i])
    slots = [0.] * len(sizes)
    for i, index in enumerate(order):
        slots[index] = min(sizes[index], budget/(len(sizes)-i))
        budget -= slots[index]
    return slots


def expected(edges, values, edits, slots):
    """Expected hits. Interpolate floor and ceil quotas, break score ties uniformly."""
    if not edges or slots <= 0:
        return 0.
    rank = rankdata([-values[e] for e in edges], method="min")
    sizes = np.bincount(rank.astype(int))
    return sum(min(1., max(0., (slots+1-rank[i])/sizes[int(rank[i])]))
               for i, e in enumerate(edges) if e in edits)


def audit(g, edits):
    raw = scores(g)
    bridges = {pair(u, v) for u, v in nx.bridges(g)}
    edges = sorted(raw["ricci"])
    leaf = {e for e in bridges if min(g.degree[x] for x in e) == 1}
    groups = [sorted(set(edges)-bridges), sorted(bridges-leaf), sorted(leaf)]
    budget = max(1, round(.05 * len(edges)))
    slots = allocate(list(map(len, groups)), budget)
    policies = {
        "split_random": ("random",)*3, "split_ricci": ("ricci",)*3,
        "split_bc": ("betweenness",)*3, "split_reg": ("reg",)*3,
        "split_simple": ("detour", "betweenness", "betweenness"),
        "split_re": ("entropy", "ricci", "ricci"),
        "split_role": ("entropy", "rg", "ricci")
    }
    raw["random"] = dict.fromkeys(edges, 0)
    for method in ("ricci", "re", "reg", "entropy_last", "betweenness"):
        yield method, expected(edges, raw[method], edits, budget), budget
    for name, keys in policies.items():
        found = sum(expected(group, raw[key], edits, slot)
                    for group, key, slot in zip(groups, keys, slots))
        yield name, found, budget


def run(panel):
    indexes = panel == "indexes"
    names = SOURCES if indexes else sorted(musique())
    trials = defaultdict(list)
    for name in names:
        for seed in range(61001, 61006 if indexes else 61004):
            for case in FAMILIES:
                data = draw(name, case, seed)
                if data is None:
                    continue
                g, q = data
                h = g.copy()
                edits = {pair(u, w) for u, _, _, w in q}
                h.add_edges_from(edits)
                for method, hits, budget in audit(h, edits):
                    trials[name, case, method].append((hits/len(edits), hits/budget))
    for (name, case, method), vals in sorted(trials.items()):
        yield dict(panel=panel, source=name, case=case, method=method, trials=len(vals),
                   recall=f"{mean(x for x, _ in vals):.9f}",
                   precision=f"{mean(y for _, y in vals):.9f}")


def summarize(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["panel"], r["case"], r["method"]].append(r)
    for (panel, case, method), values in sorted(by.items()):
        yield dict(panel=panel, case=case, method=method, sources=len(values),
                   trials=sum(int(r["trials"]) for r in values),
                   **{k: f"{mean(float(r[k]) for r in values):.7f}"
                      for k in ("recall", "precision")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", choices=("indexes", "musique", "summary"))
    args = cli.parse_args()
    if args.panel == "summary":
        rows = []
        for name in ("indexes", "musique"):
            with (OUT / f"budget_{name}.csv").open(encoding="utf-8", newline="") as file:
                rows.extend(csv.DictReader(file))
        save("budget.csv", list(summarize(rows)))
        for name in ("indexes", "musique"):
            p = OUT / f"budget_{name}.csv"
            p.with_suffix(".csv.gz").write_bytes(gzip.compress(p.read_bytes(), compresslevel=9, mtime=0))
    else:
        save(f"budget_{args.panel}.csv", list(run(args.panel)))

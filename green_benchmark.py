"""Paired structural sensitivity tests on frozen, published graph projections."""
import argparse
import csv
from collections import defaultdict
import subprocess
import sys
from functools import lru_cache
import itertools
import json
from pathlib import Path
import random

import networkx as nx
import numpy as np
from scipy.stats import rankdata

from green_guard import pair, scores
import ricciguard as rg
import graphrag_surgery as gs

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "green"
SOURCES = ("carol", "dulce", "confucius", "einstein", "kahneman", "lee", "yang", "mm")
SEEDS = range(41001, 41021)
CASES = ("shortcut", "triangle", "paired", "bridge", "leaf", "mixed", "unchanged")
METHODS = ("ricci", "entropy", "green", "re", "rg", "eg", "reg", "re_forest",
           "rg_residual", "forest", "residual", "resistance", "betweenness", "degree",
           "bridge", "entropy_last", "detour")


@lru_cache(None)
def musique():
    return json.loads((ROOT / "data/musique/relationships.json").read_text())


@lru_cache(None)
def source(name):
    folder = {"carol": "graphrag", "dulce": "operation_dulce", "mm": "mmgraphrag"}.get(
        name, "intelliexo/" + name)
    rows = (musique()[name] if "hop" in name else
            json.loads((ROOT / "data" / folder / "relationships.json").read_text()))
    evidence = defaultdict(set)
    for u, v, _, units in rows:
        if u != v:
            evidence[pair(u, v)].update(units)
    g = rg.unit_graph(nx.Graph(sorted(evidence)))
    paths = [(u, v, z) for v in g for u in g[v] for z in g[v] if u != z
             and evidence[pair(u, v)] & evidence[pair(v, z)]]
    return g, paths


def draw(name, case, seed):
    """Select a supported path in the largest component; scores never see this path."""
    g, paths = source(name)
    h = g.copy()
    rng = random.Random(seed)
    if case == "legacy":
        return g, gs.sample(gs.graph_data(), seed)
    if "+" in case:
        other = case.split("+")[1]
        t, _ = source(other)
        offset = 1 + max(g)
        add = nx.relabel_nodes(t, lambda v: v + offset)
        h = nx.compose(g, add)
        targets = sorted(max(nx.connected_components(add), key=len))
        case = "union"
    largest = max(nx.connected_components(g), key=len)
    outside = sorted(set(g) - largest)
    if case in ("bridge", "mixed") and not outside:
        return None
    pool = [p for p in paths if p[0] in largest]
    rng.shuffle(pool)
    for u, v, z in pool:
        dist = nx.single_source_shortest_path_length(g, u)
        far = sorted(w for w, d in dist.items() if d >= 3)
        near = sorted(w for w, d in dist.items() if d == 2 and w != z)
        if not far or not near:
            continue
        w, a = rng.choice(far), rng.choice(near)
        q = [(u, v, z, w)]
        if case == "triangle":
            q = [(u, v, z, a)]
        elif case == "paired":
            q.append((v, u, z, w))  # same original support triple for both edits
        elif case == "bridge":
            q = [(u, v, z, rng.choice(outside))]
        elif case == "union":
            q = [(u, v, z, rng.choice(targets))]
        elif case == "leaf":
            q = [(u, v, z, max(g) + 1)]
        elif case == "mixed":
            q.extend([(u, v, z, a), (u, v, z, rng.choice(outside)),
                      (u, v, z, max(g) + 1)])
        elif case == "unchanged":
            # A change in the text of one existing relation, invisible in this projection.
            q = [(u, v, z, v)]
        elif case != "shortcut":
            raise ValueError(case)
        return h, q
    # One small MuSiQue graph lacks a common anchor for the far and near edits.
    # The bridge and leaf experiments can still be defined on its original path.
    if "hop" in name and pool:
        u, v, z = pool[0]
        if case in ("leaf", "bridge", "unchanged"):
            w = {"leaf": max(g)+1, "bridge": rng.choice(outside), "unchanged": v}[case]
            return h, [(u, v, z, w)]
        return None
    raise ValueError(f"{name}: no eligible support")


def ranking(values, edits, population):
    """AUROC and expected number found / positives; uniform ties at the boundary."""
    edges = sorted(population)
    pos = np.array([e in edits for e in edges], bool)
    m, n = int(pos.sum()), len(edges)
    if m == 0 or n <= m:
        return None, None, None
    ranks = rankdata([values[e] for e in edges])
    auc = (ranks[pos].sum() - m*(m+1)/2) / (m*(n-m))
    def recall(k):
        threshold = np.partition(ranks, n-k)[n-k]
        frac = (k - np.count_nonzero(ranks > threshold)) / np.count_nonzero(ranks == threshold)
        return (np.count_nonzero(ranks[pos] > threshold)
                + frac * np.count_nonzero(ranks[pos] == threshold)) / m
    return auc, recall(max(1, round(.05*n))), recall(1)


def evaluate(g, questions, seed, case):
    # Shuffle IDs once per trial before tie breaking for the partition.
    h = g.copy()
    for u, v, z, w in questions:
        assert g.has_edge(u, v) and (g.has_edge(v, z) or (case == "paired" and g.has_edge(u, z)))
        assert (w in g[u]) == (case == "unchanged")
        h.add_edge(u, w)
    ids = sorted(h)
    random.Random(seed+100000).shuffle(ids)
    rename = dict(zip(sorted(h), ids))
    h = rg.unit_graph(nx.relabel_nodes(h, rename))
    q = [tuple(rename[i] for i in row) for row in questions]
    edits = {pair(u, w) for u, _, _, w in q}
    assert len(edits) == len(q)
    edges = set(h.edges)
    bridges = {pair(*e) for e in nx.bridges(h)}
    leaves = {e for e in edges if min(h.degree[v] for v in e) == 1}
    nb = len(edits & bridges)
    if case in ("union", "bridge", "leaf") or case.startswith("+"):
        assert nb == len(q)
    if case in ("shortcut", "paired", "triangle", "legacy"):
        assert nb == 0
    if case == "mixed":
        assert nb == 2
    leiden = rg.leiden(h, seed)
    k = len(set(leiden.values()))
    all_scores = scores(h)
    for method in ("leiden", *METHODS):
        a = b = c = match = on_bridges = bridge_recall = None
        if method == "leiden":
            part = leiden
        else:
            values = all_scores[method]
            a, b, c = ranking(values, edits, edges)
            if nb:
                on_bridges, bridge_recall, _ = ranking(values, edits, bridges)
            if case not in ("unchanged", "mixed"):
                category = leaves if case == "leaf" else (
                    bridges - leaves if nb else edges - bridges)
                match = ranking(values, edits, category)[0]
            part = rg.cut(h, values, k)
        assert len(set(part.values())) == k
        ok = [part[u] == part[v] == part[z] for u, v, z, w in q]
        cut = [part[u] != part[w] for u, v, z, w in q]
        joint = [x and y for x, y in zip(ok, cut)]
        broken = sum(part[u] != part[v] for u, v in edges - edits) / len(edges - edits)
        def fmt(x):
            return "" if x is None else f"{x:.9f}"
        yield dict(method=method, n=len(h), m=len(edges), k=k, targets=len(q),
                   target_bridges=nb, bridges=len(bridges), auc=fmt(a), recall5=fmt(b),
                   top1=fmt(c), bridge_auc=fmt(on_bridges), bridge_recall5=fmt(bridge_recall),
                   matched_auc=fmt(match), broken=fmt(broken), path=fmt(np.mean(ok)),
                   cut=fmt(np.mean(cut)), joint=fmt(np.mean(joint)))


def trial(spec):
    name, case, seed = spec
    data = draw(name, case, seed)
    if data is None:
        return []
    label = name + case if case.startswith("+") else name
    category = "union" if case.startswith("+") else case
    return [dict(source=label, case=category, seed=seed, **r) for r in evaluate(*data, seed, case)]


def plan(names=SOURCES):
    jobs = [(name, case, seed) for seed in SEEDS for case in CASES for name in names]
    jobs += [(x, "+"+y, seed) for x, y in itertools.combinations(names, 2)
             for seed in list(SEEDS)[:4]]
    if "carol" in names:
        jobs.extend(("carol", "legacy", seed) for seed in gs.SEEDS)
    return jobs


def save(name, rows):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT/name).open("w", newline="", encoding="utf-8") as file:
        w = csv.DictWriter(file, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--musique", action="store_true", help="use the external MuSiQue graphs")
    cli.add_argument("--shard", type=int, help=argparse.SUPPRESS)
    cli.add_argument("--resume", action="store_true", help="reuse identical cached trials")
    args = cli.parse_args()
    jobs = ([(name, case, seed) for name in sorted(musique()) for case in CASES
             for seed in range(51001, 51004)] if args.musique else plan())
    # Checkpoint in ignored scratch space; use --resume only with identical inputs.
    cache = ROOT / "build" / ("green_musique" if args.musique else "green")
    cache.mkdir(exist_ok=True, parents=True)
    if args.workers < 1:
        cli.error("workers must be positive")
    if args.shard is not None or args.workers == 1:
        for i in range(args.shard or 0, len(jobs), args.workers):
            dest = cache/f"{i}.json"
            if not (args.resume and dest.is_file()):
                dest.write_text(json.dumps(trial(jobs[i])))
            if i % 100 == 0:
                print(i, "of", len(jobs), flush=True)
        if args.shard is not None:
            sys.exit(0)
    else:
        procs = [subprocess.Popen([sys.executable, __file__, "--workers", str(args.workers),
                                  "--shard", str(i)] + (["--resume"] if args.resume else [])
                                  + (["--musique"] if args.musique else []))
                 for i in range(args.workers)]
        if any([p.wait() for p in procs]):
            raise RuntimeError("trial worker failed")
    rows = [r for i in range(len(jobs)) for r in json.loads((cache/f"{i}.json").read_text())]
    save("musique_runs.csv" if args.musique else "runs.csv", rows)

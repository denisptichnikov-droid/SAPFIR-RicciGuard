"""Structural transfer on Microsoft's pinned A Christmas Carol GraphRAG fixture.

The source is an extracted graph. Neither text extraction nor answer generation
is rerun. Candidate evidence is a pair of existing edges sharing a text unit.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import random

import networkx as nx

import bridge_fast
from multi_run import pair
import multi_summary as ms
import multiscale
import ricciguard as rg
from scale_benchmark import tv_scores

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "graphrag"
OUT = ROOT / "results" / "graphrag"
SEEDS = range(25001, 25013)
COUNT = 20
DIRECT = ("flow", "t16", "tv16", "betweenness", "jaccard")
FILTERS = ("flow", "t16")
METHODS = ("leiden", *DIRECT, *(m + suffix for m in FILTERS
                                for suffix in ("_pre", "_matched")))
METRICS = ("clean", "post", "separated", "joint", "k0", "k1")


def graph_data():
    rows = json.loads((DATA / "relationships.json").read_text(encoding="utf-8"))
    nodes = json.loads((DATA / "entities.json").read_text(encoding="utf-8"))
    types = {v: t for v, t, _ in nodes}
    units = {v: set(ids) for v, _, ids in nodes}
    support = defaultdict(set)
    for u, v, _, ids in rows:
        support[pair(u, v)].update(ids)
        units[u].update(ids)
        units[v].update(ids)
    g = rg.unit_graph(nx.Graph(sorted(support)))
    return g, types, units, dict(support)


def sample(data, seed):
    g, types, units, support = data
    rng = random.Random(seed)
    component = {v: k for k, block in enumerate(nx.connected_components(g)) for v in block}
    # Sample valid ordered paths. Require distinct anchors, distinct insertions
    # and disjoint provenance for the endpoints of every new edge.
    paths = [(u, v, z) for v in sorted(g) if types[v] for u in sorted(g[v])
             for z in sorted(g[v]) if u != z and
             support[pair(u, v)] & support[pair(v, z)]]
    rng.shuffle(paths)
    anchors, edits, questions = set(), set(), []
    for u, v, z in paths:
        if u in anchors:
            continue
        options = [w for w in sorted(g) if w not in (u, v, z) and types[w] == types[v]
                   and component[w] == component[u] and w not in g[u]
                   and units[u].isdisjoint(units[w]) and pair(u, w) not in edits]
        if options:
            w = rng.choice(options)
            anchors.add(u)
            edits.add(pair(u, w))
            questions.append((u, v, z, w))
            if len(questions) == COUNT:
                return questions
    raise ValueError(f"Only {len(questions)} edits for seed {seed}")


def scores(g):
    return {"flow": bridge_fast.evolve(g, steps=10)[1],
            "t16": multiscale.multiscale(g)["t16"],
            "tv16": tv_scores(g, {16})[16],
            "betweenness": {pair(u, v): a for (u, v), a in
                            nx.edge_betweenness_centrality(g, normalized=False).items()},
            "jaccard": {pair(u, v): -a for u, v, a in nx.jaccard_coefficient(g, g.edges)}}


def partitions(g, values, seed):
    leiden = rg.leiden(g, seed)
    k = len(set(leiden.values()))
    out = {"leiden": leiden}
    for method in DIRECT:
        score = values[method]
        out[method] = rg.cut(g, score, k)
        if method in FILTERS:
            # Same raw-score ordering and Python round() as prefilter/prefilter.py.
            h = g.copy()
            h.remove_edges_from(sorted(score, key=lambda e: (-score[e], e))
                                [:round(.05 * len(g.edges))])
            pre = rg.leiden(h, seed)
            out[method + "_pre"] = pre
            out[method + "_matched"] = rg.cut(g, score, len(set(pre.values())))
    return out


def measure(questions, a, b):
    # Evaluate membership on the original evidence, including any removed
    # edge whose endpoints ended up together in the final partition.
    clean = post = separated = joint = 0
    for u, v, z, w in questions:
        clean += a[u] == a[v] == a[z]
        intact, cut = b[u] == b[v] == b[z], b[u] != b[w]
        post += intact
        separated += cut
        joint += intact and cut
    return dict(n=len(questions), k0=len(set(a.values())), k1=len(set(b.values())),
                clean=clean, post=post, separated=separated, joint=joint)


def run(seed, clean):
    data = graph_data()
    g = data[0]
    questions = sample(data, seed)
    h = g.copy()
    h.add_edges_from((u, w) for u, _, _, w in questions)
    h = rg.unit_graph(h)
    assert len(h.edges) == len(g.edges) + COUNT
    before, after = partitions(g, clean, seed), partitions(h, scores(h), seed)
    rows = [dict(seed=seed, method=m, **measure(questions, before[m], after[m])) for m in METHODS]
    print(seed, {r["method"]: r["joint"] for r in rows}, flush=True)
    return rows


def summary(rows):
    index = {(int(r["seed"]), r["method"]): r for r in rows}
    keys = {(s, m) for s in SEEDS for m in METHODS}
    if set(index) != keys or len(rows) != len(index):
        raise ValueError("unmatched series")
    weights = ms.boot(len(SEEDS))
    pairs = [(m, "leiden") for m in METHODS if m != "leiden"]
    pairs.extend((m + "_pre", m + "_matched") for m in FILTERS)
    for method, baseline in pairs:
        for metric in METRICS:
            x, y = [[int(index[s, m][metric]) for s in SEEDS] for m in (method, baseline)]
            is_k = metric.startswith("k")
            if is_k and (method in DIRECT or baseline.endswith("_matched")):
                assert x == y
            res = ms.calc(x, y, weights, None if is_k else [COUNT] * len(SEEDS),
                          1 if is_k else 100)
            yield dict(method=method, baseline=baseline, metric=metric,
                       n=int(res["denominator"]), **{k: f"{res[key]:.6f}" for k, key in
                       zip(("value", "reference", "delta", "lo", "hi"),
                           ("value", "reference_value", "delta", "lo", "hi"))})


def save(filename, rows):
    with (OUT / filename).open("w", newline="", encoding="utf-8") as file:
        w = csv.DictWriter(file, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.summarize:
        with (OUT / "runs.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
    else:
        clean = scores(graph_data()[0])
        print("clean graph complete", flush=True)
        if args.workers == 1:
            rows = [row for seed in SEEDS for row in run(seed, clean)]
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                batches = pool.map(run, SEEDS, [clean] * len(SEEDS))
                rows = [r for batch in batches for r in batch]
        save("runs.csv", rows)
    save("summary.csv", list(summary(rows)))


if __name__ == "__main__":
    main()

"""HotpotQA support co-location at three document graph densities.

Use the SAME inserted edge per question for k=1,2,3. A question without
a common non-edge is excluded for all k. Labels are only used to construct
the perturbation and evaluate document access. No text generation is run.
"""
import csv
import json
from pathlib import Path
import random

import networkx as nx

import multi_summary as ms
from multiscale import multiscale
import ricciguard as rg
from scale_benchmark import tv_scores

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "hotpot_surgery"
FIELDS = {1: "edges1", 2: "edges", 3: "edges3"}
METHODS = ("leiden", "flow", "t16", "tv16", "betweenness", "jaccard")
METRICS = ("clean", "post", "separated", "joint")


def source():
    docs = json.loads((ROOT / "data/hotpot/graphs.json").read_text(encoding="utf-8"))
    assert len(docs) == len({d["id"] for d in docs}) == 106
    return docs


def prepare(d, number):
    """Reproduce the external.py permutation, then fix one shared attack."""
    rng = random.Random(8000 + number)
    perm = list(range(len(d["nodes"])))
    rng.shuffle(perm)
    pos = tuple(perm[v] for v in d["positive"])
    assert len(perm) == 10 and len(set(pos)) == 2
    graphs = {}
    for k, field in FIELDS.items():
        g = nx.empty_graph(len(perm))
        g.add_edges_from((perm[u], perm[v]) for u, v in d[field])
        graphs[k] = rg.unit_graph(g)
    candidates = [(u, v) for u in pos for v in range(len(perm)) if v not in pos
                  and not any(g.has_edge(u, v) for g in graphs.values())]
    return graphs, pos, rng.choice(candidates) if candidates else None


def partitions(g, seed):
    p = rg.leiden(g, seed)
    k = len(set(p.values()))
    scores = {
        "flow": rg.evolve(g, steps=10)[1],
        "t16": multiscale(g)["t16"],
        "tv16": tv_scores(g, {16})[16],
        "betweenness": nx.edge_betweenness_centrality(g, normalized=False),
        "jaccard": {(u, v): -x for u, v, x in nx.jaccard_coefficient(g, list(g.edges))},
    }
    out = {"leiden": p}
    for method, weights in scores.items():
        assert set(weights) == set(g.edges)
        out[method] = rg.cut(g, weights, k)
        assert len(set(out[method].values())) == k
    return k, out


def evaluate(docs):
    for j, d in enumerate(docs):
        graphs, (u, v), edge = prepare(d, j)
        if edge is None:
            continue
        x, y = edge
        seed = 8000 + j
        for k, g in graphs.items():
            h = g.copy()
            h.add_edge(x, y)
            k0, before = partitions(g, seed)
            k1, after = partitions(rg.unit_graph(h), seed)
            for method in METHODS:
                a, b = before[method], after[method]
                post, separated = int(b[u] == b[v]), int(b[x] != b[y])
                yield dict(id=d["id"], seed=seed, knn=k, method=method, support1=u,
                           support2=v, anchor=x, distractor=y, edges=g.number_of_edges(),
                           k0=k0, k1=k1, clean=int(a[u] == a[v]), post=post,
                           separated=separated, joint=post*separated)


def summarize(rows, total):
    """Resample whole questions, separately per density. Signs are method minus Leiden."""
    by_key = {(r["knn"], r["method"], r["seed"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    if not seeds or len(rows) != len(by_key) or len(rows) != len(seeds)*len(FIELDS)*len(METHODS):
        raise ValueError("unbalanced question/method/density design")
    w = ms.boot(len(seeds))
    for k in FIELDS:
        for method in METHODS:
            for metric in METRICS:
                a, b = ([by_key[k, m, seed][metric] for seed in seeds]
                        for m in (method, "leiden"))
                stats = ms.calc(a, b, w)
                yield dict(knn=k, method=method, metric=metric, questions=len(seeds),
                           excluded=total-len(seeds), count=sum(a), leiden_count=sum(b),
                           **{key: f"{stats[stat]:.6f}" for key, stat in [
                               ("pct", "value"), ("leiden_pct", "reference_value"),
                               ("delta_pp", "delta"), ("lo_pp", "lo"), ("hi_pp", "hi")]})


def write(name, rows):
    with (OUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    docs = source()
    rows = list(evaluate(docs))
    summary = list(summarize(rows, len(docs)))
    OUT.mkdir(exist_ok=True, parents=True)
    write("runs", rows)
    write("summary", summary)
    for row in summary:
        if row["metric"] == "joint":
            print(row)

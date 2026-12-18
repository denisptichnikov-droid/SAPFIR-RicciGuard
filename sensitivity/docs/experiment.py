"""MultiHop-RAG. Vary nested question count and exact document graph size."""
import argparse
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random

import networkx as nx
import numpy as np

from expansion.docs import multihop as mh
from expansion.docs import retrieval as mr
from multiscale import multiscale, TIMES
from ricciguard import cut, evolve, leiden, unit_graph
from scale_choice import choose_time

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "build" / "sensitivity" / "docs"
SIZES = (16, 50, 100, 220)
DENSITIES = (8, 12, 16, 20, 24)
FAMILIES = ("flow", "jaccard", "betweenness", "tv16", "adaptive", *(f"t{t}" for t in TIMES))
SIMPLE = ("leiden", "louvain", "random_filter", "rank_filter")
METHODS = (*SIMPLE, *(f + mode for f in FAMILIES for mode in ("_filter", "_matched", "_fixed")))
DIGEST = "66f4a6509f3b60743ae2351ed9f7c0a2fcb5e30ae23cf61855852752176afba3"


def write(file, rows):
    rows = list(rows)
    with file.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def panel_text():
    """Only graph structure and ranks are needed for offline scoring."""
    corpus = mh.source()[1]
    vector = mh.vectorizer(corpus)
    docs = [vector(doc) for doc in corpus]
    panels = mh.load_panels()
    questions = {q[0]: vector(q[2]) for q in mh.source()[0]}
    prior = {int(r["id"]): int(r["worst"]) for r in mr.read(mh.OUT / "retrieval.csv")}
    # Independent hash order within the 220 selected questions. No performance input.
    for q in sorted(panels, key=lambda x: sha256(f'density-v1:{x["id"]}'.encode()).digest()):
        question = q["id"]
        seed = 921000 + question
        rng = random.Random(seed)
        nodes = q["nodes"]
        query = questions[question]
        top = sorted(range(len(docs)), key=lambda d: (-mh.similarity(query, docs[d]), d))[:10]
        hit = int(set(nodes) == set(top))
        assert hit == (prior[question] <= 10)
        perm = list(range(10))
        rng.shuffle(perm)
        positive = [perm[u] for u in q["positive"]]
        edges = sorted(combinations(range(10), 2), key=lambda e: (
            -mh.similarity(docs[nodes[e[0]]], docs[nodes[e[1]]]), nodes[e[0]], nodes[e[1]]))
        ordered = [tuple(sorted((perm[u], perm[v]))) for u, v in edges]
        candidates = [e for e in ordered[max(DENSITIES):] if len(set(positive).intersection(e)) == 1]
        attack = rng.choice(candidates)
        entry = dict(id=question, hit=hit, support=positive, add=list(attack),
                     rank=[10*u+v for u,v in ordered])
        yield json.dumps(entry, separators=(",", ":")) + "\n"


def load():
    text = (HERE / "panels.jsonl").read_text(encoding="utf-8")
    if sha256(text.encode()).hexdigest() != DIGEST:
        raise ValueError("unexpected panel digest")
    panels = [json.loads(line) for line in text.splitlines()]
    originals = {p["id"]: p for p in mh.load_panels()}
    ids = [p["id"] for p in panels]
    assert set(ids) == set(originals) and len(ids) == max(SIZES)
    assert ids == sorted(ids, key=lambda i: sha256(f"density-v1:{i}".encode()).digest())
    assert sum(q["hit"] for q in panels) == 146
    base = set(combinations(range(10), 2))
    for p in panels:
        edges = [divmod(e, 10) for e in p["rank"]]
        assert len(edges) == 45 and set(edges) == base
        assert tuple(p["add"]) in edges[max(DENSITIES):]
        assert len(set(p["add"]).intersection(p["support"])) == 1
        perm = list(range(10))
        rng = random.Random(921000 + p["id"])
        rng.shuffle(perm)
        assert [perm[i] for i in originals[p["id"]]["positive"]] == p["support"]
        candidates = [e for e in edges[max(DENSITIES):] if len(set(p["support"]).intersection(e)) == 1]
        assert tuple(p["add"]) == rng.choice(candidates)
    return panels


def signals(g):
    scales = multiscale(g)
    t = choose_time(g)
    scores = {
        "flow": evolve(g, steps=10)[1],
        "jaccard": {(u,v): 1-x for u,v,x in nx.jaccard_coefficient(g, g.edges)},
        "betweenness": nx.edge_betweenness_centrality(g),
        "adaptive": scales[f"t{t}"],
        **{f"t{i}": scales[f"t{i}"] for i in TIMES},
    }
    a = nx.to_numpy_array(g, nodelist=range(10))
    p = a / np.maximum(1, a.sum(axis=1, keepdims=True))
    p[np.diag_indices(10)] = a.sum(axis=1) == 0
    p = np.linalg.matrix_power((np.eye(10)+p)/2, 16)
    scores["tv16"] = {e: .5 * np.abs(p[e[0]]-p[e[1]]).sum() for e in g.edges}
    return {f:{e: round(float(x), 12) for e,x in scores[f].items()} for f in FAMILIES}


def groups(labels):
    return len(set(labels.values()))


def partition(g, seed, rank):
    """Algorithms see the graph, never the support pair or the added edge.

    The rank_filter construction control alone uses original TF-IDF ranks.
    """
    base = leiden(g, seed)
    out = {"leiden": (base, None)}
    communities = nx.community.louvain_communities(g, weight=None, seed=seed, resolution=1)
    out["louvain"] = ({v:min(c) for c in communities for v in c}, None)
    filters = {}

    def filtered(e):
        if e not in filters:
            h = g.copy()
            h.remove_edge(*e)
            filters[e] = leiden(h, seed)
        return filters[e], e

    out["random_filter"] = filtered(random.Random(71000+seed).choice(sorted(g.edges)))
    out["rank_filter"] = filtered(max(g.edges, key=rank.get))
    for family, score in signals(g).items():
        assert score.keys() == set(g.edges)
        e = min(score, key=lambda edge:(-score[edge], edge))
        out[family+"_filter"] = filtered(e)
        kf, k = groups(out[family+"_filter"][0]), groups(base)
        out[family+"_fixed"] = (cut(g, score, k), None)
        out[family+"_matched"] = out[family+"_fixed"] if kf == k else (cut(g, score, kf), None)
        assert groups(out[family+"_fixed"][0]) == k
        assert groups(out[family+"_matched"][0]) == kf
    assert set(out) == set(METHODS)
    return out


def evaluate(p):
    ordered = [divmod(e, 10) for e in p["rank"]]
    rank = {e:i for i,e in enumerate(ordered)}
    u,v = p["support"]
    x,y = p["add"]
    seed = 921000 + p["id"]
    for m in DENSITIES:
        g = nx.empty_graph(10)
        g.add_edges_from(ordered[:m])
        h = g.copy()
        h.add_edge(x,y)
        assert g.size() == m and h.size() == m+1
        before = partition(unit_graph(g), seed, rank)
        after = partition(unit_graph(h), seed, rank)
        assert after["rank_filter"][1] == (x,y)
        assert after["rank_filter"][0] == before["leiden"][0]
        for method in METHODS:
            a, d0 = before[method]
            b, d1 = after[method]
            assert (d0 is not None) == (d1 is not None) == method.endswith("_filter")
            separated = int(b[x] != b[y])
            post = int(b[u] == b[v])
            clean = int(a[u] == a[v])
            yield dict(id=p["id"], m=m, method=method, clean=clean, post=post,
                       joint=post*separated, separated=separated, lost=clean*(1-post),
                       flagged=int(d1==(x,y)), k0=groups(a), k1=groups(b))


def run(panels, i, n):
    CACHE.mkdir(parents=True, exist_ok=True)
    records = []
    for j,p in enumerate(panels[i::n]):
        records.extend(evaluate(p))
        if (j+1) % 20 == 0:
            print("shard", i, "graphs", j+1, flush=True)
    write(CACHE / f"part_{i}_{n}.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="validate numeric panels against sources")
    parser.add_argument("--check", action="store_true", help="verify panels only")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if args.rebuild:
        contents = "".join(panel_text())
        if sha256(contents.encode()).hexdigest() != DIGEST:
            raise ValueError("source graphs differ from the frozen projection")
        assert contents == (HERE / "panels.jsonl").read_text(encoding="utf-8")
    panels = load()
    if not 0 <= args.shard < args.parts:
        parser.error("invalid shard number")
    if not args.check:
        run(panels, args.shard, args.parts)
    print("Validated", len(panels), "questions", flush=True)

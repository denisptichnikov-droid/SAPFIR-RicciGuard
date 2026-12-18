"""Evaluate the fixed and mixing-time W1 cuts on the same MultiHop-RAG panels."""
from collections import Counter

import networkx as nx
import numpy as np

from mixing.docs.cache import CACHE, GRID, graphs, load, geometry
from mixing.rules import TIMES, choices
from ricciguard import cut, leiden
from scale_choice import choose_time
from sensitivity.docs.experiment import write

RULES = ("relax", "mix", "contrast", "slowgap")
CONTROLS = ("leiden", "betweenness", "jaccard", "tv16", "tv_mix", "tv_contrast", "adaptive")
METHODS = (*CONTROLS, *RULES, *(f"t{t}" for t in GRID))
assert tuple(TIMES) == GRID


def select_times(g):
    component = min(nx.connected_components(g), key=lambda x:(-len(x), min(x)))
    assert len(component) >= 2
    selected = choices(g.subgraph(component).copy())
    out = {k:int(selected[k]) for k in RULES}
    assert set(out.values()).issubset(GRID)
    return dict(out, adaptive=choose_time(g))


def tv(g, times):
    a = nx.to_numpy_array(g, nodelist=range(10))
    p = a / np.maximum(1, a.sum(axis=1, keepdims=True))
    p[np.diag_indices(10)] = a.sum(axis=1) == 0
    p = (np.eye(10)+p)/2
    result = {}
    for t in times:
        walk = np.linalg.matrix_power(p, t)
        result[t] = {e:.5 * np.abs(walk[e[0]]-walk[e[1]]).sum() for e in g.edges}
    return result


def group_count(labels):
    return len(set(labels.values()))


def sensitivity(g, scores, k):
    """Same K, three predeclared orderings. Reverse IDs only within tied groups."""
    weights = {e:round(v, 12) for e,v in scores.items()}
    original = cut(g, weights, k)
    multiplicities = Counter(weights.values())
    tied = len(multiplicities) < len(scores)
    reverse = original
    if tied:
        ordered = sorted(weights, key=lambda e:(weights[e], e))
        reverse = cut(g, {e:i for i,e in enumerate(ordered)}, k)
    maximum = max(scores.values())
    relative = cut(g, {e:x/maximum for e,x in scores.items()}, k) if maximum else original
    assert group_count(original) == group_count(reverse) == group_count(relative) == k
    audit = dict(tied=int(tied), flat=int(len(multiplicities)==1), zero=int(max(weights.values())==0),
                 top_tie=int(multiplicities[max(weights.values())] > 1),
                 reverse_change=int(reverse != original), scale_change=int(relative != original),
                 distinct=len(multiplicities), maximum=maximum)
    return original, reverse, relative, audit


def partitions(g, seed):
    times = select_times(g)
    base = leiden(g, seed)
    k = group_count(base)
    walks = tv(g, {16, times["mix"], times["contrast"]})
    controls = {
        "betweenness": nx.edge_betweenness_centrality(g),
        "jaccard": {(u,v):1-s for u,v,s in nx.jaccard_coefficient(g, g.edges)},
        "tv16": walks[16], "tv_mix": walks[times["mix"]],
        "tv_contrast": walks[times["contrast"]],
    }
    out = {"leiden":base}
    for method,scores in controls.items():
        out[method] = cut(g, {e:round(float(x),12) for e,x in scores.items()}, k)
    audit = {}
    for t,scores in geometry(g).items():
        original, reverse, relative, detail = sensitivity(g, scores, k)
        out[f"t{t}"] = original
        times[f"t{t}"] = t
        audit[t] = (reverse, relative, detail)
    for name in (*RULES, "adaptive"):
        out[name] = out[f"t{times[name]}"]
    times.update(tv_mix=times["mix"], tv_contrast=times["contrast"], tv16=16)
    assert set(out) == set(METHODS)
    assert all(group_count(c) == k for c in out.values())
    return out, times, audit, k


def evaluate(p):
    seed = 921000 + p["id"]
    u, v = p["support"]
    x, y = p["add"]

    def success(labels):
        return int(labels[u] == labels[v] and labels[x] != labels[y])

    for m, g, h in graphs(p):
        a, t0, audit0, k0 = partitions(g, seed)
        b, t1, audit1, k1 = partitions(h, seed)
        for method in METHODS:
            clean = int(a[method][u] == a[method][v])
            post = int(b[method][u] == b[method][v])
            split = int(b[method][x] != b[method][y])
            yield "runs", dict(id=p["id"], edges=m, method=method, clean=clean, post=post,
                               separated=split, joint=post*split, lost=clean*(1-post),
                               k0=k0, k1=k1, t0=t0.get(method,0), t1=t1.get(method,0))
        for t in GRID:
            reverse, relative, detail = audit1[t]
            yield "audit", dict(id=p["id"], edges=m, time=t, **detail, flat_clean=audit0[t][2]["flat"],
                                joint=success(b[f"t{t}"]), reverse_joint=success(reverse),
                                relative_joint=success(relative))


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    records = {"runs":[], "audit":[]}
    for i, panel in enumerate(load(), 1):
        for kind, row in evaluate(panel):
            records[kind].append(row)
        if i % 50 == 0:
            print("Processed", i, flush=True)
    for name, rows in records.items():
        write(CACHE / (name+".csv"), rows)
        print(name, len(rows), flush=True)

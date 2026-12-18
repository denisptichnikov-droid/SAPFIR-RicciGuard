"""Only transport distances on observed paths with a common midpoint are needed."""
import hashlib
import json
from pathlib import Path
import sys

import networkx as nx
import numpy as np

from expansion import cases as c
from expansion.geometry import geometry
from multiscale import Lipschitz

TIMES = (1, 2, 4, 8, 12, 16, 24, 32)
EXTRA = (2, 12, 16, 32)
CACHE = c.ROOT / "build" / "sensitivity" / "queries"


def wanted(questions, ix):
    edges = set()
    for key in questions:
        ps = c.paths(ix, key)
        if len({z for v,z in ps}) > 1 and len({v for v,z in ps}) == 1:
            for v, z in ps:
                edges.update((c.pair(key[0], v), c.pair(v, z)))
    return sorted(edges)


def subset(g, needed, times=EXTRA):
    """Same dual as multiscale, without the 2-core reduction."""
    vals = {t: {} for t in times}
    for block in nx.connected_components(g):
        active = [(u, v) for u, v in needed if u in block]
        if not active:
            continue
        nodes = sorted(block)
        h = g.subgraph(nodes)
        pos = {k:i for i,k in enumerate(nodes)}
        a = nx.to_scipy_sparse_array(h, nodelist=nodes, weight=None, dtype=float, format="csr")
        prob = a.multiply(1 / np.asarray(a.sum(axis=1)).reshape(-1, 1)).tocsr()
        edges = sorted(c.pair(pos[u], pos[v]) for u,v in h.edges)
        dual = Lipschitz(len(nodes), edges)
        mat = np.eye(len(nodes))
        for t in range(1, max(times)+1):
            mat = (mat + prob @ mat)/2
            if t not in times:
                continue
            for u,v in active:
                vals[t][u,v] = round(dual.solve(mat[pos[u]]-mat[pos[v]]), 12)
    return vals


def extras(g, needed, raw):
    if not needed:
        return {}
    fingerprint = [sorted(c.pair(*e) for e in g.edges), needed, EXTRA, "unit_lazy_v1"]
    key = hashlib.sha256(json.dumps(fingerprint).encode()).hexdigest()
    filename = CACHE / (key+".json")
    if not filename.exists():
        vals = subset(g, needed)
        CACHE.mkdir(parents=True, exist_ok=True)
        filename.write_text(json.dumps([[vals[t][e] for e in needed] for t in EXTRA]))
    values = json.loads(filename.read_text())
    out = {t:dict(zip(needed,row,strict=True)) for t,row in zip(EXTRA,values,strict=True)}
    assert max(abs(raw["t16"][e] - out[16][e]) for e in needed) < 1e-9
    return {"t"+str(t):out[t] for t in EXTRA if t!=16}


def prime(key):
    facts, qs, edits = c.case(*key)
    observed = facts + list(edits.values())
    graph = c.graph(observed)
    need = wanted(qs, c.index(observed))
    if need:
        raw, _ = geometry(graph)
        extras(graph, need, raw)
    return len(need)


if __name__ == "__main__":
    offset, stride = map(int, sys.argv[1:] or ("0","1"))
    jobs = [(p,s,m) for p in (*c.PANELS,*c.WEBKB) for s in c.SEEDS for m in c.MODES]
    print(sum(map(prime, jobs[offset::stride])), "path edges cross-checked at t=16")

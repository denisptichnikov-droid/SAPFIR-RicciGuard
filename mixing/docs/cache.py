"""Compute W1 for every document edge. No access to support labels in the solver."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import networkx as nx
import numpy as np

from multiscale import Lipschitz
from ricciguard import unit_graph
from sensitivity.docs.experiment import DENSITIES, load

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "build" / "mixing" / "docs"
GRID = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128)


def graphs(panel):
    order = [divmod(e, 10) for e in panel["rank"]]
    for m in DENSITIES:
        g = nx.empty_graph(10)
        g.add_edges_from(order[:m])
        h = g.copy()
        h.add_edge(*panel["add"])
        assert g.size() == m and h.size() == m+1
        yield m, unit_graph(g), unit_graph(h)


def solve(g):
    """Propagate each signed measure and solve the unregularised graph dual.

    Multiplying signed rows avoids catastrophic cancellation at long times.
    Subtract any floating-point drift along the stationary distribution.
    Normalising each LP objective before solving makes tiny differences usable
    for the separate sensitivity control without altering the transport cost.
    """
    result = {t:{} for t in GRID}
    for component in nx.connected_components(g):
        nodes = sorted(component)
        n = len(nodes)
        if n == 1:
            continue
        indices = {u:i for i,u in enumerate(nodes)}
        edges = sorted(tuple(sorted(e)) for e in g.subgraph(nodes).edges)
        pairs = [(indices[u], indices[v]) for u,v in edges]
        solver = Lipschitz(n, pairs)
        a = nx.to_numpy_array(g, nodelist=nodes, weight=None)
        degree = a.sum(axis=1)
        p = .5 * (np.eye(n) + a/degree[:, None])
        pi = degree / degree.sum()
        i, j = np.asarray(pairs).T
        delta = np.eye(n)[i] - np.eye(n)[j]
        for t in range(1, max(GRID)+1):
            delta = delta @ p
            delta -= delta.sum(axis=1, keepdims=True)*pi
            if t not in result:
                continue
            for edge, row in zip(edges, delta, strict=True):
                scale = float(np.max(np.abs(row)))
                result[t][edge] = solver.solve(row / scale) * scale if scale else 0.
    return result


def cache_file(g):
    keys = sorted(g.edges)
    digest = hashlib.sha256(json.dumps(["diff_v1", GRID, sorted(g), keys]).encode()).hexdigest()
    return CACHE / (digest + ".json")


def geometry(g):
    path = cache_file(g)
    keys = sorted(g.edges)
    if not path.exists():
        scores = solve(g)
        data = [[scores[t][e] for e in keys] for t in GRID]
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(json.dumps(data, allow_nan=False, separators=(",",":")), encoding="utf-8")
        temp.replace(path)
    rows = json.loads(path.read_bytes())
    return {t:dict(zip(keys, row, strict=True)) for t,row in zip(GRID, rows, strict=True)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.parts:
        parser.error("invalid shard number")
    for j, p in enumerate(load()[args.shard::args.parts], 1):
        for _, g, h in graphs(p):
            geometry(g)
            geometry(h)
        if j % 20 == 0:
            print("shard", args.shard, "processed", j, flush=True)

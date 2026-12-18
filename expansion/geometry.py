"""Unlabelled geometry. Cache by observed topology only."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import time
import os
import sys
import networkx as nx
import numpy as np

from expansion.cases import CACHE, MODES, PANELS, SEEDS, case, graph, pair
from multiscale import multiscale, TIMES
from ricciguard import evolve
from scale_choice import choices


def metrics(g):
    flow = evolve(g, steps=10)[1]
    scales = multiscale(g)
    result = {f"t{t}": scales[f"t{t}"] for t in TIMES}
    result["flow"] = flow
    result["betweenness"] = {pair(*e): v for e, v in nx.edge_betweenness_centrality(g).items()}
    result["jaccard"] = {pair(u, v): 1 - s for u, v, s in nx.jaccard_coefficient(g, g.edges)}
    nodes = sorted(g)
    ix = {v: i for i, v in enumerate(nodes)}
    a = nx.to_numpy_array(g, nodelist=nodes)
    p = (np.eye(len(a)) + a / a.sum(axis=1, keepdims=True)) / 2
    p = np.linalg.matrix_power(p, 16)
    result["tv16"] = {e: .5 * np.abs(p[ix[e[0]]] - p[ix[e[1]]]).sum() for e in flow}
    return result, choices(g)


def geometry(g):
    edges = sorted(pair(u, v) for u, v in g.edges)
    digest = hashlib.sha256(json.dumps(["flow10_w1_tv16_v1", edges]).encode()).hexdigest()
    path = CACHE / "bench" / (digest + ".json")
    if not path.exists():
        scores, times = metrics(g)
        data = {method: [round(float(values[e]), 12) for e in edges]
                for method, values in scores.items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps([data, times], allow_nan=False))
        tmp.replace(path)
    data, times = json.loads(path.read_text())
    return {m: dict(zip(edges, v, strict=True)) for m, v in data.items()}, times


def run(key):
    start = time.monotonic()
    facts, qs, edits = case(*key)
    geometry(graph(facts + list(edits.values())))
    return (*key, len(edits), round(time.monotonic() - start, 1))


if __name__ == "__main__":
    jobs = [(p, s, m) for s in SEEDS for p in PANELS for m in MODES]
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    if workers == 1:
        for i, row in enumerate(map(run, jobs), 1):
            print(i, *row, flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, row in enumerate(pool.map(run, jobs), 1):
                print(i, *row, flush=True)

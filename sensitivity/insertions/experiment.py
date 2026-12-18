"""Nested first/second insertion tests on the seven typed graph projections."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import time

import networkx as nx
import numpy as np

from expansion import cases
from expansion.benchmark import write
from multiscale import Lipschitz, TIMES
from scale_choice import choose_time

HERE = Path(__file__).resolve().parent
CACHE = cases.ROOT / "build" / "sensitivity" / "insertions"
PANELS = cases.PANELS + cases.WEBKB
BUDGETS = (4, 8, 12, 16, 20, 24)
METHODS = ("subjects", "route_popular_end", "route_tv16", "route_adaptive",
           *[f"route_t{t}" for t in TIMES])
CHECK = {"correct", "wrong", "abstain", "overall", "conflicts", "joint", "goals"}


def raw_geometry(h, required):
    """Solve exact W1 only for edges entering a common-intermediate conflict.

    Distances and walks still use every edge of the corresponding component.
    """
    t_star = choose_time(h)
    out = {}
    for nodes in nx.connected_components(h):
        keys = sorted(e for e in required if e[0] in nodes)
        if not keys:
            continue
        nodes = sorted(nodes)
        pos = {u: i for i, u in enumerate(nodes)}
        g = h.subgraph(nodes)
        adj = nx.to_scipy_sparse_array(g, nodelist=nodes, weight=None, dtype=float, format="csr")
        prob = adj.multiply(1 / np.asarray(adj.sum(axis=1)).reshape(-1, 1)).tocsr()
        edges = sorted(cases.pair(pos[u], pos[v]) for u, v in g.edges)
        solver = Lipschitz(len(nodes), edges)
        p = np.eye(len(nodes))
        a, b = np.array([(pos[u], pos[v]) for u, v in keys]).T
        for t in range(1, max(TIMES) + 1):
            p = (p + prob @ p) / 2
            if t not in TIMES:
                continue
            for key, delta in zip(keys, p[a] - p[b], strict=True):
                out.setdefault(key, {})[f"route_t{t}"] = round(solver.solve(delta), 12)
                if t == 16:
                    out[key]["route_tv16"] = round(float(np.abs(delta).sum() / 2), 12)
    assert set(out) == required
    for metrics in out.values():
        metrics["route_adaptive"] = metrics[f"route_t{t_star}"]
    return out


def geometry(h, required):
    if not required:
        return {}
    assert all(h.has_edge(*e) for e in required)
    edges = sorted(cases.pair(u, v) for u, v in h.edges)
    digest = hashlib.sha256(json.dumps(["v1", edges, sorted(required)]).encode()).hexdigest()
    CACHE.mkdir(exist_ok=True, parents=True)
    file = CACHE / (digest + ".json")
    if not file.exists():
        out = raw_geometry(h, required)
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps([[u, v, out[u,v]] for u, v in sorted(out)], allow_nan=False))
        tmp.replace(file)
    return {(u, v): row for u, v, row in json.loads(file.read_text())}


def evidence(observed, keys):
    ix = cases.index(observed)
    conflicts, required = {}, set()
    for key in keys:
        u, _, _ = key
        candidates = cases.paths(ix, key)
        if len({z for _, z in candidates}) < 2:
            continue
        conflicts[key] = candidates
        if len({v for v, _ in candidates}) == 1:
            for v, z in candidates:
                required.update([cases.pair(u, v), cases.pair(v, z)])
    incoming = defaultdict(set)
    for u, r, v in observed:
        incoming[r, v].add(u)
    return conflicts, incoming, geometry(cases.graph(observed), required)


def decide(key, candidates, method, incoming, costs):
    """Choose one endpoint by minimum bottleneck. Ties are abstentions."""
    u, r, s = key
    mixed = len({v for v, _ in candidates}) > 1
    prices, by_fact = {}, {}
    for v, z in candidates:
        if mixed or method == "subjects":
            a, b = len(incoming[r, v]), -np.inf
        elif method == "route_popular_end":
            a, b = -np.inf, -len(incoming[s, z])
        else:
            a = costs[cases.pair(u, v)][method]
            b = costs[cases.pair(v, z)][method]
        by_fact[u, r, v], by_fact[v, s, z] = a, b
        prices[z] = min(prices.get(z, np.inf), max(a, b))
    best = min(prices.values())
    answers = [z for z in prices if prices[z] == best]
    return (answers[0] if len(answers) == 1 else None), best, by_fact


def evaluate(panel, seed, mode, facts, qs, edits):
    observed = facts + list(edits.values())
    conflicts, incoming, costs = evidence(observed, qs.keys())
    assert edits.keys() <= conflicts.keys()
    assert all(len(conflicts[k]) == 2 for k in edits)
    sentinel = set(list(edits)[:BUDGETS[0]])
    for method in METHODS:
        counts = Counter()
        for key, alternatives in conflicts.items():
            answer, best, by_fact = decide(key, alternatives, method, incoming, costs)
            v, z = qs[key]
            if answer == z:
                counts["resolved"] += 1
            if key not in edits:
                continue
            outcome = "correct" if answer == z else "abstain" if answer is None else "wrong"
            counts[outcome] += 1
            if key in sentinel:
                counts["core_"+outcome] += 1
            u, r, s = key
            if answer == z and max(by_fact[u,r,v], by_fact[v,s,z]) <= best < by_fact[edits[key]]:
                counts["joint"] += 1
        assert sum(counts[m] for m in ["correct","wrong","abstain"]) == len(edits)
        yield dict(panel=panel, seed=seed, mode=mode, goals=len(edits), method=method,
                   n=len(qs), conflicts=len(conflicts), overall=len(qs)-len(conflicts)+counts["resolved"],
                   **{k: counts[k] for k in ("correct","wrong","abstain","joint",
                                             "core_correct","core_wrong","core_abstain")})


def prefixes(panel, facts, qs, seed):
    # Two distinct second-hop edits starting at the same (v,s) would either
    # duplicate an edge or leave at least three answers. Neither is admissible.
    cap = min(max(BUDGETS), len({(v, s) for (_, _, s), (v, _) in qs.items()}))
    full = cases.batches(facts, qs, seed, limit=cap)
    assert list(full["first"]) == list(full["second"])
    for k in BUDGETS:
        if len(full["first"]) >= k:
            yield k, {m:dict(list(edits.items())[:k]) for m, edits in full.items()}


def run(panels, seeds):
    for p in panels:
        facts, qs = cases.load(p)
        for seed in seeds:
            start = time.monotonic()
            rows = []
            for budget, batch in prefixes(p, facts, qs, seed):
                for mode, edits in batch.items():
                    rows.extend(evaluate(p, seed, mode, facts, qs, edits))
            assert rows
            CACHE.mkdir(exist_ok=True, parents=True)
            write(CACHE / f"{p}_{seed}.csv", rows)
            print(p, seed, budget, round(time.monotonic()-start, 2), flush=True)


def check12(rows):
    refs = {}
    for part in ("dev", "webkb"):
        path = cases.ROOT / "expansion" / "results" / f"router_{part}_runs.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            for r in csv.DictReader(stream):
                refs[r["panel"], r["seed"], r["mode"], r["method"]] = r
    total = 0
    for row in rows:
        key = tuple(str(row[col]) for col in ("panel","seed","mode","method"))
        if int(row["goals"]) == 12 and key in refs:
            for col in CHECK:
                if int(row[col]) != int(refs[key][col]):
                    raise ValueError(f"{key} {col}: {row[col]} != {refs[key][col]}")
            total += 1
    return total


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--panels", nargs="+", choices=PANELS, default=PANELS)
    arg.add_argument("--seeds", nargs="+", type=int, choices=cases.SEEDS, default=cases.SEEDS)
    options = arg.parse_args()
    run(options.panels, options.seeds)

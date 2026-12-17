"""Verify J = (m - n + K) - b - r - D on every post-injection partition.

n and m describe the observed (edited) projection. The original edges and
target paths are used only for the audit, never for producing the labels.
"""
import networkx as nx

import hybrid_index as hi
from multi_run import pair
import scale_benchmark as sb


def audit(g, h, labels, inserted, paths):
    """Measure each term independently, including connectivity within parts."""
    if set(g) != set(h) or set(labels) != set(h):
        raise ValueError("the vertices or partition do not match")
    original = {pair(u, v) for u, v in g.edges}
    edited = {pair(u, v) for u, v in h.edges}
    targets = {pair(u, w) for u, _, _, w in paths}
    if (original & inserted or edited != original | inserted or targets != inserted
            or len(paths) != len(inserted)):
        raise ValueError("expected one new edge per target")
    inner = nx.Graph()
    inner.add_nodes_from(h)
    inner.add_edges_from((u, v) for u, v in edited if labels[u] == labels[v])
    n, m, k = len(h), len(edited), len(set(labels.values()))
    if nx.number_connected_components(inner) != k:
        raise ValueError("disconnected partition block")
    b = sum(labels[u] != labels[v] for u, v in original)
    r = inner.number_of_edges() - (n-k)
    separated = sum(labels[u] != labels[v] for u, v in inserted)
    damage = joint = 0
    for u, v, z, w in paths:
        if not (g.has_edge(u, v) and g.has_edge(v, z)):
            raise ValueError("missing support edge")
        if labels[u] != labels[w]:
            if labels[u] == labels[v] == labels[z]:
                joint += 1
            else:
                damage += 1
    if r < 0 or separated != m-n+k-b-r or joint != separated-damage:
        raise AssertionError("cut accounting failed")
    return dict(n=n, m=m, K=k, b=b, r=r, D=damage, J=joint,
                separated=separated, goals=len(inserted))


def verify(panel):
    ref = {(r["seed"], r["method"]): r for r in hi.load() if r["panel"] == panel}
    totals = {m: dict(panel=panel, method=m, runs=0) for m in hi.METHODS}
    for case, paths, transfer in sb.panel(panel):
        seed, g, h, inserts = case[:4]
        scores = hi.geometry(h, panel, transferred=transfer is not None)
        partitions = hi.partitions(h, scores, seed)
        for method in hi.METHODS:
            values = audit(g, h, partitions[method], inserts, paths)
            saved = ref.pop((seed, method))
            check = dict(k1=values["K"], inside=values["goals"]-values["separated"],
                         joint=values["J"], goals=values["goals"])
            for key, value in check.items():
                if saved[key] != value:
                    raise ValueError(f"{panel} {seed} {method}: inconsistent {key}")
            row = totals[method]
            row["runs"] += 1
            for key, value in values.items():
                row[key] = row.get(key, 0) + value
    if ref or any(r["runs"] != len(hi.PANELS[panel]) for r in totals.values()):
        raise ValueError(f"{panel}: incomplete replay")
    return list(totals.values())


if __name__ == "__main__":
    results = []
    for name in hi.PANELS:
        results.extend(verify(name))
        print(name, flush=True)
    sb.write_csv(hi.OUT / "identity.csv", results)

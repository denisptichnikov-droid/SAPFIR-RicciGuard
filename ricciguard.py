"""Reproducible small-graph reference implementation of the SAPFIR v5 partition rule.
Integer node IDs, simple undirected graph, no self-loops, unit initial lengths.
No external services. W1 uses an unregularized transportation problem.
"""
import argparse
import json
import math
from heapq import heappop, heappush
from pathlib import Path
import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import floyd_warshall

EPS = 1e-14
FLOOR = 1e-12


def transport(supply, demand, cost):
    """Minimum balanced transport cost by successive shortest augmenting paths.

    At each step, nonzero shipments give reverse arcs. Updating potentials by
    truncated shortest distances keeps residual reduced costs nonnegative.
    Only the real-valued round-off tolerance EPS can discard a residual mass.
    """
    s, d = list(supply), list(demand)
    m, n = len(s), len(d)
    if abs(math.fsum(s) - math.fsum(d)) > 1e-11:
        raise ValueError("unbalanced transport")
    if min(s+d, default=0) < 0:
        raise ValueError("negative input mass")
    if not m or not n:
        return 0.
    if m == 1:
        return math.fsum(z*w for z, w in zip(d, cost[0]))
    if n == 1:
        return math.fsum(s[i]*cost[i][0] for i in range(m))
    f = [[0.]*n for _ in range(m)]
    p = [0.]*(m+n)
    for start in range(m):
        while s[start] > EPS:
            dist = [math.inf]*(m+n)
            pred = [-1]*(m+n)
            dist[start] = 0.
            queue = [(0., start)]
            while queue:
                g, u = heappop(queue)
                if g > dist[u]:
                    continue
                if u >= m and d[u-m] > EPS:
                    break
                if u < m:
                    for j, c in enumerate(cost[u]):
                        v = m+j
                        alt = g + max(0., c+p[u]-p[v])
                        if alt < dist[v]:
                            dist[v], pred[v] = alt, u
                            heappush(queue, (alt, v))
                else:
                    j = u-m
                    for v in range(m):
                        if f[v][j] > EPS:
                            alt = g + max(0., -cost[v][j]+p[u]-p[v])
                            if alt < dist[v]:
                                dist[v], pred[v] = alt, u
                                heappush(queue, (alt, v))
            else:
                if math.fsum(s) > 1e-11:
                    raise ArithmeticError("unroutable supply")
                return math.fsum(f[i][j]*cost[i][j] for i in range(m) for j in range(n))
            for z in range(m+n):
                p[z] += min(dist[z], g)
            end = u
            delta = min(s[start], d[end-m])
            while u != start:
                if u < m:
                    delta = min(delta, f[u][pred[u]-m])
                u = pred[u]
            u = end
            while u != start:
                v = pred[u]
                if u >= m:
                    f[v][u-m] += delta
                else:
                    f[u][v-m] -= delta
                u = v
            s[start] -= delta
            d[end-m] -= delta
    return math.fsum(f[i][j]*cost[i][j] for i in range(m) for j in range(n))


def validate(G):
    if (G.is_directed() or G.is_multigraph() or nx.number_of_selfloops(G)
            or not all(isinstance(v, (int, np.integer)) for v in G)):
        raise ValueError("expected simple undirected loop-free graph with integer IDs")


def unit_graph(G):
    validate(G)
    g = nx.Graph()
    g.add_nodes_from(sorted(map(int, G)))
    g.add_edges_from(sorted((min(int(u),int(v)),max(int(u),int(v))) for u,v in G.edges))
    return g


def _step(size, edges, lengths):
    i, j = edges.T
    adjacency = csr_matrix((lengths,(i,j)),shape=(size,size))
    dist = floyd_warshall(adjacency, directed=False)
    measures = np.zeros((size,size))
    measures[i,j] = measures[j,i] = np.exp(-lengths**2)
    normalizer = measures.sum(axis=1)
    if min(normalizer) == 0:
        raise ArithmeticError("neighbor weights underflow")
    measures *= (0.5/normalizer)[:,None]
    np.fill_diagonal(measures, 0.5)
    ratios = []
    for u,v in edges:
        # In a metric, common mass can stay in place at no cost.
        diff = measures[u]-measures[v]
        a, b = np.flatnonzero(diff>EPS), np.flatnonzero(diff < -EPS)
        cost = dist[a[:,None], b].tolist()
        w = transport(diff[a].tolist(), (-diff[b]).tolist(), cost)
        ratios.append(w / dist[u,v])
    return np.array(ratios)


def evolve(G, steps=10, history=False):
    """Return initial curvature, normalized lengths, diagnostics, optional trajectory.

    History has rows (iteration, edge, pre-update curvature, post-update length).
    Geodesic distance is used in kappa. The multiplier acts on the edge length.
    """
    if not isinstance(steps,int) or steps < 1:
        raise ValueError("steps must be positive")
    g = unit_graph(G)
    initial, final, trace = {}, {}, []
    diag = dict(floors=0, pairs=0, isolates=0)
    for component in nx.connected_components(g):
        vertices = sorted(component)
        if len(vertices) == 1:
            diag["isolates"] += 1
            continue
        idx = {v:i for i,v in enumerate(vertices)}
        keys = sorted((min(u,v),max(u,v)) for u,v in g.subgraph(vertices).edges)
        pairs = np.array([(idx[u],idx[v]) for u,v in keys])
        length = np.ones(len(keys))
        if len(keys) == 1:
            # K2 has identical lazy measures. Its scale is undetermined after
            # collapse; retaining unit length is the unique mean-one convention.
            diag["pairs"] += 1
            initial[keys[0]] = 1.
            final[keys[0]] = 1.
            if history:
                trace.extend((t,keys[0],1.,1.) for t in range(1,steps+1))
            continue
        for t in range(1,steps+1):
            ratio = _step(len(vertices),pairs,length)
            if t == 1:
                initial.update(zip(keys, (1.-ratio).tolist()))
            new_length = length*ratio
            diag["floors"] += int(np.sum(new_length<FLOOR))
            new_length = np.maximum(new_length, FLOOR)
            length = new_length/new_length.mean()
            if not np.all(np.isfinite(length)):
                raise ArithmeticError("nonfinite length")
            if history:
                trace.extend((t,e,float(1.-r),float(z)) for e,r,z in zip(keys,ratio,length))
        final.update(zip(keys,length.tolist()))
    return initial, final, diag, trace


def cut(G, scores, k):
    """Delete highest scores first to k components, ties by increasing IDs.

    Reverse Kruskal avoids recomputing connectivity at each deletion.
    """
    if not nx.number_connected_components(G) <= k <= len(G):
        raise ValueError("unattainable component count")
    uf = nx.utils.UnionFind(sorted(G))
    c = len(G)
    for u,v in sorted(scores, key=lambda e:(round(scores[e],12),-e[0],-e[1])):
        if c == k:
            break
        if uf[u] != uf[v]:
            uf.union(u,v)
            c -= 1
    if c != k:
        raise ValueError("incomplete edge scores")
    return {v:min(group) for group in uf.to_sets() for v in group}


def leiden(G, seed):
    if not G.number_of_edges():
        return {v:v for v in G}
    communities = nx.community.leiden_communities(
        G, resolution=1., seed=seed, metric="modularity", weight=None, theta=0.01)
    return {v:min(group) for group in communities for v in group}


def analyze(G, seed=0, steps=10):
    g = unit_graph(G)
    labels = leiden(g, seed)
    k = len(set(labels.values()))
    curvature,length,diag,_ = evolve(g,steps)
    overlap = {e: len(g[e[0]].keys() & g[e[1]].keys())/max(g.degree(e[0]),g.degree(e[1]))
               for e in length}
    scores = {"flow":length, "static":{e:-v for e,v in curvature.items()},
              "overlap":{e:-v for e,v in overlap.items()}}
    parts = {"leiden":labels}
    parts.update({m:cut(g,s,k) for m,s in scores.items()})
    return parts, curvature, length, overlap, diag


def compare(G, seed=0, steps=10):
    return analyze(G,seed,steps)[0]


def eligible(u,v,parts,curvature,tau=None):
    """Optional gate for an original fact. The gate does not alter partitioning."""
    return (parts[u] == parts[v] and
            (tau is None or curvature[min(u,v),max(u,v)] >= tau-1e-12))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path, help='JSON with nodes and edges (integer pairs)')
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--steps",type=int,default=10)
    parser.add_argument("--tau",type=float,help="optional minimum initial curvature of internal facts")
    args = parser.parse_args()
    data = json.loads(args.graph.read_text(encoding="utf-8-sig"))
    g = nx.Graph()
    g.add_nodes_from(data.get("nodes",[]))
    g.add_edges_from(data["edges"])
    parts, curv, length, overlap, diag = analyze(g,args.seed,args.steps)
    rows = [dict(u=u,v=v,kappa=curv[u,v],length=length[u,v],overlap=overlap[u,v],
                 internal=parts["flow"][u]==parts["flow"][v],
                 eligible=eligible(u,v,parts["flow"],curv,args.tau)) for u,v in sorted(curv)]
    result = dict(seed=args.seed,steps=args.steps,tau=args.tau,partitions=parts,edges=rows,diagnostics=diag)
    args.out.write_text(json.dumps(result,indent=2,sort_keys=True),encoding="utf-8")


if __name__ == "__main__":
    main()

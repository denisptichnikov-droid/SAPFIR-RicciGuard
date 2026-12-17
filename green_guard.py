"""Topology-only audit scores. High means inspect first, never automatically delete."""
import networkx as nx
import numpy as np
from scipy.stats import rankdata

from entanglement import GaussianGraph
from multiscale import component
from ricciguard import unit_graph


def pair(u, v):
    return min(u, v), max(u, v)


def ricci16(g):
    """W1 after 16 lazy steps on the original unit metric, i.e. 1-kappa_16."""
    out = {}
    for nodes in nx.connected_components(g):
        if len(nodes) == 2:
            out[tuple(sorted(nodes))] = 0.0
        elif len(nodes) > 2:
            out.update(component(g.subgraph(nodes), (16,), nonlazy=False)["t16"])
    return out


def response_scores(field):
    """Rank-one downdates. Green loss across opposite remote responses, trace
    loss and a control using only the normalized post-deletion covariance.
    """
    r, k = field.green, field.K
    remote, trace, residual = {}, {}, {}
    for i, j in zip(*np.where(np.triu(k, 1) < 0)):
        e = field.nodes[i], field.nodes[j]
        w = -k[i, j]
        z = r[:, i] - r[:, j]
        c = w / (1 - w * (z[i] - z[j]))
        trace[e] = float(c * (z @ z))
        x = r[i, i] + c * z[i]**2
        y = r[j, j] + c * z[j]**2
        residual[e] = float(-(r[i, j] + c * z[i]*z[j]) / np.sqrt(x*y))
        z[[i, j]] = 0.0
        remote[e] = float(c * np.maximum(z, 0).sum() * np.maximum(-z, 0).sum())
    return remote, trace, residual


def scores(g, mu=1.0, *, t16=None):
    """All pilot graphs are simple unweighted projections with integer vertex IDs.
    Optional precomputed t16 must come from this same observed graph.
    """
    g = unit_graph(g)
    edges = list(g.edges)
    field = GaussianGraph(g, mu)
    stats = field.edge_scores(dict.fromkeys(g, 0))
    entropy = stats["share"]
    green, forest, residual = response_scores(field)
    ricci = ricci16(g) if t16 is None else t16
    if set(ricci) != set(edges):
        raise ValueError("curvature scores do not cover the observed edges")
    bridges = {pair(u, v) for u, v in nx.bridges(g)}
    bc = nx.edge_betweenness_centrality(g, normalized=False)
    detour = {}
    h = g.copy()
    for e in edges:
        if e in bridges:
            detour[e] = 0
        else:
            h.remove_edge(*e)
            detour[e] = nx.shortest_path_length(h, *e)
            h.add_edge(*e)
    out = dict(ricci=ricci, entropy=entropy, green=green, forest=forest,
               residual=residual, resistance=stats["resistance"],
               bridge={e: int(e in bridges) for e in edges},
               betweenness={pair(*e): v for e, v in bc.items()},
               degree={e: g.degree[e[0]] * g.degree[e[1]] for e in edges},
               detour=detour,
               entropy_last={e: entropy[e] - 2*int(e in bridges) for e in edges})
    # Fixed equal-weight mean ranks with average ranks for ties. Never fit on labels.
    def ranks(name):
        return rankdata([round(float(out[name][e]), 12) for e in edges])
    a, b, c = ranks("ricci"), ranks("entropy"), ranks("green")
    for name, vec in (("re", (a+b)/2), ("rg", (a+c)/2), ("eg", (b+c)/2),
                      ("reg", (a+b+c)/3), ("re_forest", (a+b+ranks("forest"))/3),
                      ("rg_residual", (a+ranks("residual")+c)/3)):
        out[name] = dict(zip(edges, vec))
    return {name: {e: round(float(x), 12) for e, x in values.items()}
            for name, values in out.items()}

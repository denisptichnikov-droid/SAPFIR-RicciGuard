"""Cut curves and tie-aware edge ranking for a scored undirected graph."""

from itertools import groupby
from math import isfinite
from operator import itemgetter

import networkx as nx


def _pairs(edges):
    return {(u, v) if u <= v else (v, u) for u, v in edges}


def _boundary(g, pairs):
    # At any stage a pair occurs once at each component touching exactly one end.
    boundary = {v: set() for v in g}
    for i, (u, v) in enumerate(pairs):
        if u != v:
            boundary[u].add(i)
            boundary[v].add(i)
    return boundary


def _join(boundary, root, child):
    """Cancel the two copies of each pair newly internal to this component."""
    a, b = boundary[root], boundary.pop(child)
    size = len(a) + len(b)
    a.symmetric_difference_update(b)
    return (size - len(a)) // 2


def evaluate(g, scores, inserted, supports, k):
    """Return labels at k, ROC AUC against all and support negatives, and cut curve.

    Keys of scores are ascending ID pairs for all physical edges. Higher scores
    indicate greater suspicion. Pair marks are unordered and may include
    nonadjacent nodes. Only scored edges participate in AUC. Each curve row is
    (group count, internal inserted pairs, separated support pairs), in increasing
    group-count order. AUC is None for an empty positive or negative class.

    Reverse Kruskal uses exactly the 12-place scores and ID order of ricciguard.cut.
    Merging by component size moves each pair end at most log2(n) times, keeping
    the curve calculation independent of how many k values are requested.
    """
    if g.is_directed() or g.is_multigraph() or nx.number_of_selfloops(g):
        raise ValueError("expected a simple undirected graph")
    if len(scores) != g.number_of_edges() or any(
        u >= v or not g.has_edge(u, v) or not isfinite(score)
        for (u, v), score in scores.items()
    ):
        raise ValueError("expected one finite score per edge, keyed by ascending IDs")
    positives = _pairs(inserted)
    evidence = _pairs(supports)
    if any(u not in g or v not in g for u, v in positives | evidence):
        raise ValueError("marked pair endpoint outside graph")
    ins = _boundary(g, positives)
    sup = _boundary(g, evidence)
    internal = sum(u == v for u, v in positives)
    broken = sum(u != v for u, v in evidence)
    count = len(g)
    curve = [(count, internal, broken)]
    uf = nx.utils.UnionFind(sorted(g))
    labels = {v: v for v in g} if k == count else None
    ranked = sorted(((round(score, 12), e) for e, score in scores.items()),
                    key=lambda x: (x[0], -x[1][0], -x[1][1]))
    pos = neg = sup_neg = wins2 = sup_wins2 = 0
    for _, tie in groupby(ranked, key=itemgetter(0)):
        p = a = s = 0
        for _, edge in tie:
            if edge in positives:
                p += 1
            else:
                a += 1
                s += edge in evidence
            u, v = edge
            x, y = uf[u], uf[v]
            if x == y:
                continue
            uf.union(x, y)
            root = uf[x]
            child = y if root == x else x
            internal += _join(ins, root, child)
            broken -= _join(sup, root, child)
            count -= 1
            curve.append((count, internal, broken))
            if count == k:
                labels = {}
                for group in uf.to_sets():
                    name = min(group)
                    labels.update(dict.fromkeys(group, name))
        # Negatives at lower scores give one win. Tied negatives give half.
        wins2 += p * (2 * neg + a)
        sup_wins2 += p * (2 * sup_neg + s)
        pos += p
        neg += a
        sup_neg += s
    if labels is None:
        raise ValueError("unattainable component count")
    auc = {"all": wins2 / (2 * pos * neg) if pos and neg else None,
           "support": sup_wins2 / (2 * pos * sup_neg) if pos and sup_neg else None}
    curve.reverse()
    return labels, auc, curve

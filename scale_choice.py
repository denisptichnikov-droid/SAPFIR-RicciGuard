"""Global time of a lazy walk from undirected graph structure only."""
from collections import Counter

import networkx as nx
import numpy as np

from multiscale import TIMES

EPS = 1e-12


def _first_max(values):
    maximum = max(values)
    return next(t for t, score in zip(TIMES, values, strict=True)
                if maximum - score <= EPS)


def best_time(a, b):
    """Maximise the retained gap between two decay factors on the grid."""
    if not 0 <= b <= a <= 1:
        raise ValueError("need 0 <= b <= a <= 1")
    return _first_max([a**t - b**t for t in TIMES])


def block_time(g):
    """Largest nonstationary eigengap of the lazy walk on a connected block."""
    if len(g) < 3:
        return TIMES[0]
    if not nx.is_connected(g):
        raise ValueError("need one connected block")
    adjacency = nx.to_numpy_array(g, weight=None, dtype=float)
    scale = 1 / np.sqrt(adjacency.sum(axis=1))
    symmetric = scale[:, None] * adjacency * scale[None, :]
    # The spectrum of P=(I+D^-1 A)/2 is real and lies in [0,1].
    eig = (1 + np.linalg.eigvalsh(symmetric)[::-1]) * 0.5
    modes = np.clip(eig[1:], 0, 1)
    return _first_max([float(np.max(-np.diff(modes**t))) for t in TIMES])


def _median(votes):
    total = sum(votes.values())
    cumulative = 0
    for t in TIMES:
        cumulative += votes[t]
        if 2 * cumulative >= total:
            return t
    raise AssertionError("invalid vote weights")


def _block_votes(g):
    votes = Counter()
    for component in nx.connected_components(g):
        if len(component) > 1:
            block = g.subgraph(component)
            votes[block_time(block)] += block.number_of_edges()
    return votes


def choices(g, *, controls=True):
    """Use only the graph. Deleting bridges is restricted to scale selection."""
    if g.is_directed() or g.is_multigraph() or nx.number_of_selfloops(g):
        raise ValueError("expected a simple undirected graph")
    edges = g.number_of_edges()
    bridges = list(nx.bridges(g)) if edges else []
    cyclic = nx.Graph(g)
    cyclic.remove_edges_from(bridges)
    votes = _block_votes(cyclic)
    votes[TIMES[0]] += len(bridges)
    assert sum(votes.values()) == edges
    result = dict(adaptive=_median(votes), bridges=len(bridges), edges=edges)
    if controls:
        result.update(bridge=1 if 2 * len(bridges) >= edges else 16,
                      spectrum=_median(_block_votes(g)))
    return result


def choose_time(g):
    """Return one time to score all edges of the original observed graph."""
    return choices(g, controls=False)["adaptive"]

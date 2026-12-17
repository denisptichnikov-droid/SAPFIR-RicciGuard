"""Gaussian field on a weighted graph. Dense reference implementation, nats."""
from collections import defaultdict
from functools import cached_property
import math

import networkx as nx
import numpy as np


def _logdet(matrix):
    # All matrices are positive definite. The empty determinant is one.
    return 2.0 * np.log(np.diag(np.linalg.cholesky(matrix))).sum()


def _pair_mi(x, y, cross):
    """Classical mutual information of two scalar Gaussian coordinates."""
    return -0.5 * math.log1p(-(cross * cross) / (x * y))


class GaussianGraph:
    """Pure state psi(phi) proportional to exp(-phi.T @ K @ phi / 2).

    K = L + mu I is the precision up to a factor of two. Use conductances,
    not edge lengths. Methods work on a snapshot of a simple undirected graph.
    """

    def __init__(self, graph, mu=1.0):
        if graph.is_directed() or graph.is_multigraph() or nx.number_of_selfloops(graph):
            raise ValueError("use a simple undirected graph without loops")
        if not math.isfinite(mu) or mu <= 0:
            raise ValueError("mu must be finite and positive")
        self.nodes = tuple(sorted(graph))
        self.index = {v: i for i, v in enumerate(self.nodes)}
        w = nx.to_numpy_array(graph, nodelist=self.nodes, weight="weight")
        if not np.isfinite(w).all() or (w < 0).any():
            raise ValueError("weights must be finite and nonnegative")
        self.K = np.diag(w.sum(axis=1) + mu) - w
        self.K.setflags(write=False)

    @cached_property
    def green(self):
        inv = np.linalg.inv(self.K)
        inv.setflags(write=False)
        return inv

    def _blocks(self, labels):
        if labels.keys() != self.index.keys():
            raise ValueError("partition must label exactly the graph vertices")
        groups = defaultdict(list)
        for node, i in self.index.items():
            groups[labels[node]].append(i)
        return list(groups.values())

    def coupling(self, labels):
        """Half log(prod det K_C / det K) for a fixed partition."""
        local = sum(_logdet(self.K[np.ix_(c, c)]) for c in self._blocks(labels))
        return float(0.5 * (local - _logdet(self.K)))

    def renyi2(self, region):
        """Entanglement of the region with its entire complement."""
        a = set(region)
        if not a <= self.index.keys():
            raise ValueError("unknown vertex")
        return self.coupling({v: v in a for v in self.nodes})

    def mutual_information(self, a, b):
        """I2(A:B) for disjoint regions, which need not cover the graph."""
        a, b = set(a), set(b)
        if a & b:
            raise ValueError("regions must be disjoint")
        return self.renyi2(a) + self.renyi2(b) - self.renyi2(a | b)

    def response(self, source, target):
        """Return d<phi_target>/dJ_source for |psi|^2 tilted by exp(2 J.T phi).

        Rows and columns follow sorted vertex IDs in the target and source.
        This Green function is a model response, not an LLM attribution.
        """
        rows = [self.index[v] for v in sorted(set(target))]
        cols = [self.index[v] for v in sorted(set(source))]
        return self.green[np.ix_(rows, cols)]

    def edge_scores(self, labels):
        """Score every positive edge without refitting the partition.

        delta: coupling(G) - coupling(G-e). short: same for length-two walks.
        share: fraction of endpoint I2 lost. resistance: screened leverage.
        One full inverse and one inverse per block, then O(1) per edge.
        """
        k, g = self.K, self.green
        local = np.zeros_like(k)
        for c in self._blocks(labels):
            block = np.ix_(c, c)
            local[block] = np.linalg.inv(k[block])
        d = k.diagonal()
        edges = list(zip(*np.where(np.triu(k, 1) < 0)))
        short_mass = np.zeros(len(d))
        for i, j in edges:
            if labels[self.nodes[i]] != labels[self.nodes[j]]:
                term = 0.5 * k[i, j] ** 2 / (d[i] * d[j])
                short_mass[i] += term
                short_mass[j] += term

        out = {m: {} for m in ("delta", "short", "share", "resistance")}
        for i, j in edges:
            u, v = e = (self.nodes[i], self.nodes[j])
            w = -k[i, j]
            x, y, z = g[i, i], g[j, j], g[i, j]
            resistance = w * (x + y - 2 * z)
            full_change = math.log1p(-resistance)
            a, b = local[i, i], local[j, j]
            if labels[u] == labels[v]:
                block_change = math.log1p(-w * (a + b - 2 * local[i, j]))
                term = 0.0
            else:
                block_change = math.log1p(-w * a) + math.log1p(-w * b)
                term = 0.5 * w * w / (d[i] * d[j])
            out["resistance"][e] = float(resistance)
            out["delta"][e] = 0.5 * (full_change - block_change)
            # Removing e also changes the normalizers of its incident edges.
            out["short"][e] = float(term - w * (
                (short_mass[i] - term) / (d[i] - w)
                + (short_mass[j] - term) / (d[j] - w)))

            # Sherman-Morrison for the (i,j) block of (K - w bb^T)^-1.
            # The momentum cross term vanishes once the edge is absent.
            factor = w / (1.0 - resistance)
            p, q = x - z, z - y
            after = _pair_mi(x + factor*p*p, y + factor*q*q, z + factor*p*q)
            before = _pair_mi(x, y, z) + _pair_mi(d[i], d[j], w)
            out["share"][e] = 1.0 - after / before
        return out

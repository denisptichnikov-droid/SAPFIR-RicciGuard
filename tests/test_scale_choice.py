"""Label-free scale selection and its limits on a graph with ambiguous edits."""
import math
import unittest

import networkx as nx
import numpy as np

from multi_metrics import evaluate
from multiscale import multiscale
from scale_choice import best_time, block_time, choose_time


GRID = (1, 4, 8, 16, 24)


class TestScaleChoice(unittest.TestCase):
    def test_best_time_exhaustive_grid(self):
        # Include endpoints, repeated modes and a near-tie in favour of t=24.
        pairs = [(i / 20, j / 20) for i in range(21) for j in range(i + 1)]
        for a, b in pairs + [(1, 1 - 2e-14), (0.984, 0.957)]:
            with self.subTest(a=a, b=b):
                scores = {t: a**t - b**t for t in GRID}
                high = max(scores.values())
                expected = min(t for t, score in scores.items() if high - score <= 1e-12)
                self.assertEqual(best_time(a, b), expected)

    def test_invalid_mode_pairs(self):
        for a, b in [(1.01, 0), (0.4, -0.01), (0.2, 0.3),
                     (math.nan, 0.1), (0.5, math.nan), (math.inf, 0)]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                best_time(a, b)

    def test_block_against_powered_walk(self):
        # Diagonalise powers of the actual row-stochastic matrix. Include
        # repeated eigenvalues and an irregular block with unequal degrees.
        irregular = nx.cycle_graph(15)
        irregular.add_edges_from([(0, 3), (0, 5), (1, 7)])
        graphs = [nx.cycle_graph(n) for n in (3, 8, 12, 16, 30)] + [irregular]
        for graph in graphs:
            adj = nx.to_numpy_array(graph, weight=None)
            walk = (np.eye(len(graph)) + adj / adj.sum(axis=1, keepdims=True)) / 2
            scores = {}
            for t in GRID:
                eig = np.linalg.eigvals(np.linalg.matrix_power(walk, t))
                # Eigenvalues in ascending order, excluding the stationary mode.
                scores[t] = np.diff(np.sort(eig.real)[:-1]).max()
            expected = min(t for t in GRID if max(scores.values()) - scores[t] <= 1e-12)
            with self.subTest(size=len(graph)):
                self.assertEqual(block_time(graph), expected)

    def test_edgeless_graphs_and_forests(self):
        for graph in (nx.Graph(), nx.empty_graph(10), nx.path_graph(9),
                      nx.disjoint_union(nx.star_graph(5), nx.path_graph(4))):
            with self.subTest(size=len(graph)):
                self.assertEqual(choose_time(graph), 1)

    def test_lower_edge_median(self):
        # C12 votes for t=8. Eleven bridges leave the cycle in the majority,
        # the twelfth gives an exact tie and the shorter time must win.
        graph = nx.cycle_graph(12)
        graph.add_edges_from((0, i) for i in range(12, 23))
        self.assertEqual(choose_time(graph), 8)
        graph.add_edge(0, 23)
        self.assertEqual(choose_time(graph), 1)
        # One large cycle outweighs two smaller ones despite fewer blocks.
        mixed = nx.disjoint_union_all([nx.cycle_graph(n) for n in (8, 8, 20)])
        self.assertEqual(choose_time(mixed), 16)

    def test_relabeling_isolates_and_no_mutation(self):
        graph = nx.disjoint_union(nx.cycle_graph(12), nx.cycle_graph(8))
        graph.add_edge(0, 12)
        original = graph.copy()
        self.assertEqual(choose_time(graph), 8)
        self.assertTrue(nx.utils.graphs_equal(graph, original))
        changed = nx.Graph()
        changed.add_nodes_from(range(100, 200))
        changed.add_edges_from((7 - 3*v, 7 - 3*u) for u, v in reversed(list(graph.edges)))
        self.assertEqual(choose_time(changed), 8)

    def test_path_counterexample_to_universal_auc_optimum(self):
        graph = nx.path_graph(6)
        scores = multiscale(graph)
        for t in GRID:
            # Same observed graph. With one positive among five edges,
            # a tie contributes half a win against each tied negative.
            for edit, later_auc in [((2, 3), 1.0), ((1, 2), 0.625)]:
                with self.subTest(time=t, edit=edit):
                    _, auc, _ = evaluate(graph, scores[f"t{t}"], {edit}, set(), k=2)
                    self.assertEqual(auc["all"], 0.75 if t == 1 else later_auc)


if __name__ == "__main__":
    unittest.main()

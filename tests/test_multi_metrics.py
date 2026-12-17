"""Independent small-graph checks for the full reverse-Kruskal curve."""

from itertools import combinations
import random
import unittest

import networkx as nx

from multi_metrics import evaluate
from ricciguard import cut


def _naive(scores, marked, good):
    positive = set(scores) & marked

    def compare(other):
        if not positive or not other:
            return None
        wins = 0
        for e in positive:
            for f in other:
                x, y = round(scores[e], 12), round(scores[f], 12)
                wins += (x > y) + 0.5 * (x == y)
        return wins / (len(positive) * len(other))

    neg = set(scores) - positive
    return {"all": compare(neg), "support": compare(neg & good)}


class MultiMetrics(unittest.TestCase):
    def compare_all(self, g, scores, inserted, supports):
        left = {tuple(sorted(e)) for e in inserted}
        right = {tuple(sorted(e)) for e in supports}
        auc = _naive(scores, left, right)
        reference = {}
        curve = []
        for k in range(nx.number_connected_components(g), len(g) + 1):
            part = cut(g, scores, k)
            reference[k] = part
            curve.append((k, sum(part[u] == part[v] for u, v in left),
                          sum(part[u] != part[v] for u, v in right)))
        for k, labels in reference.items():
            with self.subTest(n=len(g), m=g.number_of_edges(), k=k):
                self.assertEqual(evaluate(g, scores, inserted, supports, k),
                                 (labels, auc, curve))

    def test_isolates_and_disconnected_nonedge_supports(self):
        g = nx.Graph([(20, 10), (30, 20), (3, 5)])
        g.add_node(99)
        scores = {(10, 20): 1., (20, 30): 2., (3, 5): 0.}
        inserted, supports = {(30, 20)}, {(30, 10), (99, 5), (10, 3), (3, 5)}
        self.compare_all(g, scores, inserted, supports)
        _, auc, curve = evaluate(g, scores, inserted, supports, 4)
        self.assertEqual(auc, {"all": 1., "support": 1.})
        self.assertEqual(curve, [(3, 1, 2), (4, 0, 3), (5, 0, 3), (6, 0, 4)])

    def test_rounded_ties_and_overlapping_marks(self):
        g = nx.cycle_graph(4)
        scores = {(0, 1): 1., (1, 2): 1. + 2e-13, (2, 3): 1., (0, 3): 1.}
        inserted = {(2, 1), (1, 2)}
        supports = set(scores) | {(3, 1)}
        self.compare_all(g, scores, inserted, supports)
        part, auc, _ = evaluate(g, scores, inserted, supports, 3)
        self.assertEqual(part, {0: 0, 1: 1, 2: 2, 3: 2})
        self.assertEqual(auc, {"all": 0.5, "support": 0.5})

    def test_empty_classes_and_edgeless_graphs(self):
        self.compare_all(nx.Graph(), {}, set(), set())
        self.compare_all(nx.empty_graph(3), {}, set(), {(0, 1), (0, 0)})
        g = nx.path_graph(3)
        scores = {(0, 1): -5., (1, 2): -2.}
        for inserted in [set(), set(scores), {(0, 1)}]:
            self.compare_all(g, scores, inserted, {(0, 2), (0, 1)})

    def test_random_partitions_every_k(self):
        rng = random.Random(80165)
        for _ in range(40):
            n = rng.randrange(2, 14)
            pairs = list(combinations(range(n), 2))
            rng.shuffle(pairs)
            g = nx.empty_graph(n)
            g.add_edges_from(pairs[:rng.randrange(len(pairs) + 1)])
            scores = {e: rng.choice([-1., 0., 1., 2., 2. + 3e-13])
                      for e in pairs if g.has_edge(*e)}
            inserted = {e for e in scores if rng.random() < 0.3}
            supports = {(v, u) for u, v in pairs if rng.random() < 0.55}
            self.compare_all(g, scores, inserted, supports)

    def test_invalid_inputs(self):
        g = nx.empty_graph(3)
        g.add_edge(0, 2)
        for k in (0, 1, 4):
            with self.assertRaises(ValueError):
                evaluate(g, {(0, 2): 1.0}, set(), set(), k)
        for scores in ({}, {(0, 1): 1.}, {(2, 0): 1.}, {(0, 2): float("nan")}):
            with self.assertRaises(ValueError):
                evaluate(g, scores, set(), set(), 2)


if __name__ == "__main__":
    unittest.main()

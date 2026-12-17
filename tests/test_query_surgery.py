"""Falsifiable checks for the query-local threshold and its stability radius."""
from itertools import product
from math import inf
import unittest

from query_surgery import certified, radius, select, thresholds


class TestQuerySurgery(unittest.TestCase):
    def setUp(self):
        # Answers share a bridge. A has a backup chain.
        self.paths = {"A": [("h", "x"), ("h", "u")], "B": [("h", "y")]}
        self.s = {"h": 1, "x": 2, "u": 3, "y": 5}

    def test_minimum_over_paths(self):
        self.assertEqual(thresholds(self.paths, self.s), {"A": 2, "B": 5})
        self.assertEqual(select(self.paths, self.s), ({"A"}, 2))
        self.assertEqual(radius(self.paths, self.s), 1.5)
        self.assertEqual(select({}, {}), (set(), None))
        self.assertIsNone(radius({}, {}))
        self.assertEqual(radius({"one": [(1,), (2,)]}, {1: 1, 2: 3}), inf)

    def test_exact_radius_and_boundary_tie(self):
        for eps in (0, 1, 1.49, 1.5, 2):
            lo = {e: x-eps for e, x in self.s.items()}
            hi = {e: x+eps for e, x in self.s.items()}
            self.assertEqual(certified(self.paths, lo, hi), {"A"} if eps < 1.5 else set())
        midpoint = {e: 3.5 if 2 <= x <= 5 else x for e, x in self.s.items()}
        self.assertEqual(select(self.paths, midpoint), ({"A", "B"}, 3.5))
        self.assertEqual(radius(self.paths, midpoint), 0)

    def test_box_criterion_with_shared_edges(self):
        # All 6^4 boxes on {0, 1, 2}. The exact clipping witness is on this grid.
        intervals = [(l, h) for l in range(3) for h in range(l, 3)]
        for box in product(intervals, repeat=len(self.s)):
            lo = {e: v[0] for e, v in zip(self.s, box)}
            hi = {e: v[1] for e, v in zip(self.s, box)}
            stable = set(self.paths)
            for vec in product(*(range(l, h+1) for l, h in box)):
                winners, _ = select(self.paths, dict(zip(self.s, vec)))
                stable &= winners if len(winners) == 1 else set()
            self.assertEqual(certified(self.paths, lo, hi), stable)

    def test_missing_support_cannot_be_repaired(self):
        # A new low-risk path changes the winner even when old scores are fixed.
        extended = dict(self.paths, C=[("h",)])
        self.assertEqual(select(extended, self.s), ({"C"}, 1))
        self.assertEqual(select(self.paths, dict(self.s, h=6))[0], {"A", "B"})
        with self.assertRaises(ValueError):
            certified(self.paths, self.s, dict(self.s, x=1))
        with self.assertRaises(ValueError):
            select(self.paths, dict(self.s, x=float("nan")))
        with self.assertRaises(ValueError):
            select({"A": [()]}, {})

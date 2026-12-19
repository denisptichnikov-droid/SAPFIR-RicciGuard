import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import extra


class HoldoutTest(unittest.TestCase):
    def test_control_respects_both_fine_levels_and_known_edges(self):
        # The edge 0->2 is within the right fine cluster only. For 0->1
        # destination 3 is a neighbor, 4 and 5 are the two allowed controls.
        held = np.array([[0, 1], [0, 2], [6, 3], [6, 4], [6, 5]])
        edges = np.array([[3, 0]])
        f = np.array([0, 1, 2, 3, 3, 3, 3])
        g = np.array([0, 1, 0, 2, 3, 4, 5])
        a = np.array([0, 1, 0, 0, 0, 1, 1])
        b = np.array([0, 0, 0, 0, 1, 1, 1])
        v = extra.edge_score(held, edges, (a, f), (b, g))
        self.assertEqual(v["n"], 1)
        self.assertEqual(v["left_hit"], 0.)
        self.assertEqual(v["right_hit"], 1.)
        self.assertEqual(v["left_null"], .5)
        self.assertEqual(v["right_null"], 0.)
        self.assertEqual(v["delta"], 1.5)

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
import audit


class SharedSupportTest(unittest.TestCase):
    def test_pairwise_agreement(self):
        held = np.array([[0, 1], [0, 2], [6, 3], [6, 4], [6, 5]])
        edges = np.array([[3, 0]])
        f = np.array([0, 1, 2, 3, 3, 3, 3])
        g = np.array([0, 1, 0, 2, 3, 4, 5])
        a = np.array([0, 1, 0, 0, 0, 1, 1])
        b = np.array([0, 0, 0, 0, 1, 1, 1])
        p = {"U": (a, f), "R": (b, g)}
        result = common.controls(p, held, edges, "UR")
        self.assertEqual(result["U"]["n"], 1)
        self.assertEqual(result["U"]["excess"], -.5)
        self.assertEqual(result["R"]["excess"], 1.)
        w = {m: [p[m]] for m in "UR"}
        together = common.standardize(w, "UR")
        pairwise = audit.matched(w["U"], w["R"], "fine_exact")
        self.assertEqual(together["U"]["h90"], pairwise["left"])
        self.assertEqual(together["R"]["h90"], pairwise["right"])

    def test_three_methods(self):
        coarse = np.array([0, 0, 1, 1, 2, 2])
        p = {"U": [(coarse, np.array([0, 0, 1, 1, 2, 2]))],
             "R": [(coarse, np.array([0, 1, 0, 1, 2, 2]))],
             "G": [(coarse, np.array([0, 0, 1, 1, 1, 1]))]}
        x = common.standardize(p, "URG")
        self.assertEqual(x["G"]["mass"], 1)
        self.assertEqual(x["G"]["cover"], .5)
        self.assertEqual(x["U"]["h90"], 1.)
        self.assertAlmostEqual(x["R"]["h90"], 1/3)

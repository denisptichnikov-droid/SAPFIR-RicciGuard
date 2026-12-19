"""Run with python -m unittest discover -s nesting/tests."""
import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit


class AuditTest(unittest.TestCase):
    def test_exact_null(self):
        for sizes, parents in [([1, 2, 3], [4, 2]), ([10, 2], [9, 3]), ([4, 4], [4, 4])]:
            f = np.repeat(np.arange(len(sizes)), sizes)
            seen = []
            for chosen in itertools.combinations(range(len(f)), parents[0]):
                c = np.zeros(len(f), int)
                c[list(chosen)] = 1
                seen.append(audit.nesting(f, c)[2])
            expected = audit.expected90(np.array(sizes), np.array(parents))
            np.testing.assert_allclose(np.mean(seen, axis=0), expected, atol=1e-14)

    def test_sibling_pairs(self):
        t = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        u = np.array([0, 0, 1, 1, 2, 2, 2, 3])
        self.assertEqual(audit.siblings(t, u, t, u)["sibling_f1"], 1.)
        rng = np.random.default_rng(42)
        for _ in range(25):
            c, f = rng.integers(3, size=(2, 8))
            def group(x, y):
                return {(i, j) for i in range(8) for j in range(i)
                        if x[i] == x[j] and y[i] != y[j]}
            true, pred = group(t, u), group(c, f)
            self.assertAlmostEqual(audit.siblings(c, f, t, u)["sibling_f1"],
                                   2*len(true & pred)/(len(true)+len(pred)))

    def test_same_sizes_distinct_organization(self):
        f = np.repeat(np.arange(4), 2)
        separated = np.tile([0, 1], 4)
        together = f//2
        for design in ["joint_exact", "joint_bins", "fine_exact"]:
            m = audit.matched([(separated, f)], [(together, f)], design)
            self.assertEqual(m["delta"], 1.)
            self.assertEqual(m["cover_left"], 1.)
        np.testing.assert_allclose(audit.alignment(f, f), [1., 1.])
        np.testing.assert_allclose(audit.alignment(together, separated), [-1/6, 0.])

    def test_threshold(self):
        f = np.repeat(np.arange(2), [10, 9]).astype(np.uint16)
        c = np.array([0]*9+[1]*9+[0], dtype=np.uint16)
        np.testing.assert_array_equal(audit.nesting(f, c)[2], [True, False])


if __name__ == "__main__":
    unittest.main()

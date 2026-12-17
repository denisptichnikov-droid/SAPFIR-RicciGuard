"""Check the ablation and detector helpers in ablation_real/ and their stored outputs."""
import csv
import re
import sys
import unittest
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ablation_real"))
import ablation_real as ar  # noqa: E402
import detector as dt  # noqa: E402


class DetectorStatsTest(unittest.TestCase):
    def test_perfect_reversed_and_threshold(self):
        edges = [(0, i) for i in range(1, 21)]
        ins = {(0, 1), (0, 2)}
        perfect = {e: (1.0 if e in ins else 0.0) - 1e-3 * e[1] for e in edges}
        s = dt.stats(perfect, ins)
        self.assertEqual(s["auc"], 1.0)
        self.assertEqual(s["tpr@fpr5"], 1.0)
        reverse = {e: -v for e, v in perfect.items()}
        r = dt.stats(reverse, ins)
        self.assertEqual(r["auc"], 0.0)
        self.assertEqual(r["tpr@fpr10"], 0.0)
        # One negative above both positives: FPR 1/18 > 5 % hides them, 10 % admits them.
        mixed = dict(perfect)
        mixed[(0, 3)] = 5.0
        m = dt.stats(mixed, ins)
        self.assertEqual(m["tpr@fpr5"], 0.0)
        self.assertEqual(m["tpr@fpr10"], 1.0)
        self.assertAlmostEqual(m["auc"], 17 / 18)
        tied = {e: 0.0 for e in edges}
        t = dt.stats(tied, ins)
        self.assertAlmostEqual(t["auc"], 0.5)
        self.assertAlmostEqual(t["tpr@fpr10"], 0.1)
        self.assertAlmostEqual(t["recall@top10"], 0.1)


class TotalVariationTest(unittest.TestCase):
    def test_tv_matches_direct_definition(self):
        g = nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (5, 6)])
        s = ar.tv_scores(g)
        self.assertEqual(set(s), {tuple(sorted(e)) for e in g.edges})
        for comp in nx.connected_components(g):
            nodes = sorted(comp)
            a = nx.to_numpy_array(g.subgraph(nodes), nodelist=nodes)
            p = 0.5 * np.eye(len(nodes)) + 0.5 * a / a.sum(1, keepdims=True)
            pt = np.linalg.matrix_power(p, ar.T)
            for u, v in g.subgraph(nodes).edges:
                i, j = nodes.index(u), nodes.index(v)
                self.assertAlmostEqual(s[tuple(sorted((u, v)))], 0.5 * np.abs(pt[i] - pt[j]).sum())
                self.assertTrue(0 <= s[tuple(sorted((u, v)))] <= 1)


class StoredOutputsTest(unittest.TestCase):
    def test_detector_auc_matches_v040(self):
        with (ROOT / "results/multiscale/auc.csv").open(encoding="utf-8") as f:
            ref = {(r["dataset"], r["method"]): float(r["value"]) for r in csv.DictReader(f) if r["negative"] == "all"}
        for name in ("geo", "twowiki"):
            text = (ROOT / f"ablation_real/results/detector_{name}.txt").read_text(encoding="utf-8")
            for method in ("t16", "flow", "betweenness", "jaccard"):
                line = next(l for l in text.splitlines() if l.startswith(method.ljust(12)))
                auc = float(re.search(r"auc ([0-9.]+)", line).group(1))
                self.assertAlmostEqual(auc, ref[name, method], places=3, msg=(name, method))


if __name__ == "__main__":
    unittest.main()

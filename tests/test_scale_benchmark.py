"""Controls for the scale benchmark, with no expensive flow or W1 recomputation."""
import csv
import random
import unittest

import networkx as nx
import numpy as np

import scale_benchmark as sb
from scale_detector import recall


class TestScaleBenchmark(unittest.TestCase):
    def test_unseen_edges_and_shared_hub_edits(self):
        facts, queries = sb.ex.wiki()
        opts, old = sb.unseen_options(facts, queries)
        self.assertTrue(old)
        for i, choices in opts.items():
            for v in choices:
                self.assertNotIn(sb.mr.pair(queries[i][0], v), old)
        for name in ("twowiki", "hubs"):
            seed, _, _, ins, _, _, _, info = next(
                sb.mr.chain_cases(name, options=opts, seeds=[1501]))
            edits = sb.restored_edits(facts, info["edits"], seed)
            self.assertEqual(len(edits), 48)
            self.assertFalse(edits & old)
            if name == "twowiki":
                original = ins
            else:
                self.assertEqual(ins, original)
        perm = list(range(3))
        random.Random(501).shuffle(perm)
        self.assertEqual(sb.restored_edits([(0, "x", 1), (1, "x", 2)],
                                          [(perm[2], "x", perm[0])], 501), {(0, 2)})

    def test_tv_against_dense_powers(self):
        graph = nx.disjoint_union(nx.cycle_graph(8), nx.path_graph(2))
        a = nx.to_numpy_array(graph)
        p = (np.eye(len(graph)) + a / a.sum(axis=1, keepdims=True)) / 2
        for t, scores in sb.tv_scores(graph, {1, 4, 16, 24}).items():
            m = np.linalg.matrix_power(p, t)
            for u, v in graph.edges:
                self.assertAlmostEqual(scores[u, v], 0.5 * abs(m[u] - m[v]).sum())

    def test_tied_roc_and_vertical_segment(self):
        edges = [(0, i) for i in range(1, 23)]
        ins = set(edges[-2:])
        tied = recall(dict.fromkeys(edges, 0), ins)
        self.assertAlmostEqual(tied["tpr5"], 0.05)
        self.assertAlmostEqual(tied["tpr10"], 0.10)
        values = {e: (2 if e == edges[0] else int(e in ins)) for e in edges}
        self.assertEqual(recall(values, ins)["tpr5"], 1)

    def test_recorded_scale_choices(self):
        for name in sb.PANELS:
            with self.subTest(panel=name):
                rows = sb.load_panel(name)
                for r in rows["adaptive"]:
                    self.assertIn(int(r["t1"]), sb.TIMES)
                    if 2 * int(r["bridges"]) >= int(r["edges"]):
                        self.assertEqual(int(r["t1"]), 1)

    def test_previous_curves_and_document_joint(self):
        with (sb.mr.OUT / "at40.csv").open(encoding="utf-8") as src:
            ref = list(csv.DictReader(src))
        for name in sb.mr.DATASETS:
            rows = sb.load_panel(name)
            for r in ref:
                if r["dataset"] == name:
                    key = "inside40" if r["interpolation"] == "linear" else "step40"
                    result = sb.paired(rows[r["method"]], rows["t16"], key)
                    self.assertAlmostEqual(result["value"], float(r["inside"]))
            if name == "hotpot":
                self.assertEqual(sum(bool(x["inside40"]) for x in rows["t16"]), 65)
                self.assertEqual(sum(int(x["joint"]) for x in rows["t16"]), 30)
                self.assertEqual(sum(int(x["joint"]) for x in rows["leiden"]), 27)

    def test_oracle_and_paired_differences(self):
        with (sb.OUT / "oracle.csv").open(encoding="utf-8") as src:
            for r in csv.DictReader(src):
                sign = -1 if r["metric"] in ("step40", "inside40") else 1
                for m in ("adaptive", "best_fixed"):
                    self.assertGreaterEqual(sign * (float(r["oracle"]) - float(r[m])), -1e-6)
        with (sb.OUT / "paired.csv").open(encoding="utf-8") as src:
            for r in csv.DictReader(src):
                self.assertAlmostEqual(float(r["delta"]), float(r["value"]) -
                                       float(r["reference_value"]), delta=2e-6)

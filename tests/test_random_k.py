"""Check paired K comparisons from saved counts and replay the first random order."""
import csv
import random
import unittest

import ricciguard as rg
from multi_run import chain_cases
from review_v04 import random_k


class RandomKTest(unittest.TestCase):
    def test_paired_orders_and_seed_summary(self):
        with (random_k.OUT / "random_k_runs.csv").open(encoding="utf-8") as f:
            rows = [{key: int(value) for key, value in r.items()} for r in csv.DictReader(f)]
        self.assertEqual(len(rows), 16 * 32)
        self.assertEqual(len({r["shuffle_seed"] for r in rows}), len(rows))
        first = rows[0]
        seed, _, graph, _, _, targets, predict, _ = next(chain_cases("twowiki"))
        self.assertEqual(first["seed"], seed)
        edges = sorted(tuple(sorted(e)) for e in graph.edges())
        random.Random(first["shuffle_seed"]).shuffle(edges)
        scores = {edge: -i for i, edge in enumerate(edges)}
        for key in ("leiden", "hybrid"):
            answers = predict(rg.cut(graph, scores, first["k_" + key]), True)
            self.assertEqual(answers.count("C"), first[f"random_{key}_all"])
            self.assertEqual(sum(answers[i] == "C" for i in targets), first[f"random_{key}_targets"])

        with (random_k.OUT / "random_k_summary.csv").open(encoding="utf-8") as f:
            saved = list(csv.DictReader(f))
        for row, expected in zip(random_k.summarize(rows), saved, strict=True):
            self.assertEqual(row["seeds"], 16)
            self.assertEqual(row["n"], 16 * (48 if row["scope"] == "targets" else 227))
            for key, value in row.items():
                if isinstance(value, float):
                    self.assertAlmostEqual(value, float(expected[key]), places=5)
                else:
                    self.assertEqual(str(value), expected[key])

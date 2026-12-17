"""Verify the frozen 5% prefilter and matched controls on saved paired runs."""
import csv
import unittest

import hybrid_index as hi


class TestHybridIndex(unittest.TestCase):
    def test_prefilter_replay(self):
        table = {(r["panel"], r["seed"], r["method"]): r for r in hi.load()}
        path = hi.OUT.parent / "review_v04" / "prefilter_runs.csv"
        count = 0
        with path.open(newline="", encoding="utf-8") as src:
            for old in csv.DictReader(src):
                if float(old["q"]) != hi.Q:
                    continue
                p, s, m = old["dataset"], int(old["seed"]), old["method"]
                key, k = ("clean", "k0") if old["scope"] == "clean_all" else ("target", "k1")
                self.assertEqual(table[p, s, m][k], int(old["k_hybrid"]))
                for method, name in [(m, "hybrid"), (m+"_cut", "matched_k"), ("leiden", "leiden")]:
                    self.assertEqual(table[p, s, method][key], int(old[name]))
                count += 1
        self.assertEqual(count, 64)

    def test_common_loss(self):
        a = dict(pre="CCCA", post="CWCC")
        b = dict(pre="CCCC", post="CXXA")
        self.assertEqual(hi.shared_loss(a, b), (1, 2, 3))

    def test_paired_results(self):
        runs = hi.load()
        for r in runs:
            self.assertEqual(r["target"]+r["wrong"]+r["abstain"], r["goals"])
            self.assertEqual(r["post"].count("C"), r["target"])
            self.assertEqual(r["post"].count("W"), r["wrong"])
            self.assertEqual(r["u1"], r["target"]-r["wrong"])
            self.assertLessEqual(r["joint"], min(r["target"], r["goals"]-r["inside"]))
        for name, rows in zip(("summary", "paired"), hi.summarize(runs), strict=True):
            with (hi.OUT / f"{name}.csv").open(newline="", encoding="utf-8") as src:
                self.assertEqual(list(csv.DictReader(src)),
                                 [{k: str(v) for k, v in r.items()} for r in rows])

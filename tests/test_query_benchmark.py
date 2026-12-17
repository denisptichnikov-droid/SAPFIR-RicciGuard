"""Audit the local surgery experiment from recorded runs, without new W1 solves."""
import csv
import unittest

import query_benchmark as qb


def saved(name):
    with (qb.OUT / f"{name}.csv").open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


class TestQueryBenchmark(unittest.TestCase):
    def test_second_hop_and_joint(self):
        q = (0, "a", 1, "b", 2)
        paths = [(1, 2), (3, 4)]
        scores = {(0, 1): 2, (1, 2): 3, (0, 3): 1, (3, 4): 8}
        self.assertEqual(qb.decide("first_flow", scores, 0, "a", paths), ({4}, 1))
        self.assertEqual(qb.decide("flow", scores, 0, "a", paths), ({2}, 3))
        # A correct answer can coexist with the inserted first edge.
        self.assertFalse(qb.joint("flow", scores, 3, q, 3))
        scores[0, 3] = 4
        self.assertTrue(qb.joint("flow", scores, 3, q, 3))

    def test_ties_and_empty_context(self):
        paths = [(1, 2), (3, 4)]
        self.assertEqual(qb.decide("degree", {1: 2, 3: 2}, 0, "a", paths), ({2, 4}, 2))
        values = {("a", 1): 2, ("a", 3): 1}
        self.assertEqual(qb.decide("subjects", values, 0, "a", paths), ({4}, 1))
        # A two-way tie gets half credit in expected accuracy. An empty
        # context gets none. Both count as abstentions in utility.
        r = qb.record("geo", 1, "leiden", 5, 6, 2, 1, 1, 1, 2, 4)
        self.assertEqual((r["abstain"], r["expected"], r["u1"], r["u2"], r["u5"]),
                         (2, 2.5, 1, 0, -3))

    def test_matched_runs_and_summaries(self):
        runs = saved("runs")
        for r in runs:
            for key in ("seed", "goals", "n", *qb.METRICS):
                r[key] = float(r[key]) if key == "expected" else int(r[key])
            self.assertEqual(r["target"]+r["wrong"]+r["abstain"], r["goals"])
            self.assertLessEqual(r["joint"], r["target"])
            for cost in (1, 2, 5):
                self.assertEqual(r[f"u{cost}"], r["target"]-cost*r["wrong"])
            if r["method"] != "leiden":
                self.assertEqual(r["clean"], r["n"])
                self.assertEqual(r["expected"], r["target"]+r["abstain"]/2)
            if r["method"] == "full":
                self.assertEqual(r["abstain"], r["goals"])
        summary, paired = qb.summarize(runs)
        self.assertEqual(saved("summary"), [{k: str(v) for k, v in r.items()} for r in summary])
        self.assertEqual(saved("paired"), paired)

    def test_distinct_clean_lists(self):
        lists = saved("lists")
        self.assertTrue(lists)
        for r in lists:
            self.assertEqual(int(r["exact"])+int(r["narrowed"]), int(r["lists"]))
            self.assertLessEqual(int(r["retained"]), int(r["gold"]))
            if r["method"] == "full":
                self.assertEqual(int(r["narrowed"]), 0)
                self.assertEqual(int(r["retained"]), int(r["gold"]))

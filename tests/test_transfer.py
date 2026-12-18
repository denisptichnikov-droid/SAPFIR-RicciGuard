"""Fast checks of graph construction, invariants and paired summaries, offline."""
from collections import Counter
import unittest

from expansion import cases
from expansion.docs import multihop
from expansion.models import choose, percentile, decide
from expansion.summary import matrix, read


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.facts = [(i, "r", 10+i) for i in range(6)] + [(10+i, "s", 20+i) for i in range(6)]
        self.qs = cases.questions(self.facts, [("r", "s")])

    def test_matched_positions(self):
        batches = cases.batches(self.facts, self.qs, 38101)
        self.assertEqual(set(batches["first"]), set(batches["second"]))
        self.assertEqual(len(batches["first"]), 6)
        for key in self.qs:
            alternatives = []
            for mode in ("first", "second"):
                ix = cases.index(self.facts + list(batches[mode].values()))
                paths = cases.paths(ix, key)
                self.assertEqual(len(paths), 2)
                self.assertIn(self.qs[key], paths)
                alternatives.append({z for _, z in paths})
                self.assertEqual(len({v for v, _ in paths}), 2 if mode == "first" else 1)
            self.assertEqual(*alternatives)

    def test_swap_is_balanced(self):
        swaps = cases.batches(self.facts, self.qs, 38101, swap=True)["swap"]
        self.assertEqual(len(swaps), 6)
        self.assertCountEqual([v for _, _, v in swaps.values()], [v for v, _ in self.qs.values()])

    def test_ambiguous_path_removed(self):
        facts = self.facts + [(0, "r", 50), (50, "s", 20)]
        self.assertNotIn((0, "r", "s"), cases.questions(facts, [("r", "s")]))

    def test_percentile_ties(self):
        self.assertEqual(percentile(dict(a=1, b=1, c=2, d=3)),
                         dict(a=.25, b=.25, c=.625, d=.875))

    def test_local_time_and_abstention(self):
        paths = [((0, "r", 1), (1, "s", 3)), ((0, "r", 2), (2, "s", 4))]
        edges = [e for p in paths for e in p]
        flat = dict.fromkeys(edges, .5)
        signal = flat | {edges[1]: .8}
        self.assertEqual(choose(paths, {16:signal, 1:flat, 4:signal}), 4)
        self.assertEqual(decide(paths, flat).winners, {3, 4})
        self.assertEqual(decide(paths, signal).winners, {4})

    def test_reserve_excluded(self):
        for name in ("flare", "strategyqa", "scifact"):
            with self.assertRaises(ValueError):
                cases.load(name)

    def test_paired_results(self):
        rows = read("runs.csv")
        methods, cube = matrix(rows)
        self.assertEqual(cube.shape[:4], (4, 3, 8, 23))
        for r in rows:
            c, w, a = (int(r[k]) for k in ("correct", "wrong", "abstain"))
            self.assertEqual(c + w + a, int(r["goals"]))
            self.assertEqual(c - w, int(r["u1"]))
            self.assertLessEqual(int(r["joint"]), c)
            if r["mode"] == "swap" and r["method"] == "subjects":
                self.assertEqual(c, w)
            if r["mode"] == "second" and r["method"] in {"subjects", "degree", "first_flow"}:
                self.assertEqual(c+w, 0)
        targets = read("targets.csv")
        self.assertEqual(len(targets), 4*3*8*12)
        for panel in cases.PANELS:
            def keys(mode):
                return Counter((x["seed"], x["start"], x["r"], x["s"], x["mid"], x["answer"])
                               for x in targets if x["mode"] == mode and x["panel"] == panel)
            self.assertEqual(keys("first"), keys("second"))

    def test_multihop_disjoint(self):
        panels = multihop.load_panels()
        self.assertEqual(len(panels), 220)
        self.assertEqual(len({x["nodes"][v] for x in panels for v in x["positive"]}), 440)

    def test_route_uses_only_observed_paths(self):
        from expansion.router import route
        choices = {"subjects": "count", "adaptive": "geometry"}
        self.assertEqual(route([(1, 2), (1, 3)], "adaptive", choices), "geometry")
        self.assertEqual(route([(4, 3), (1, 2)], "adaptive", choices), "count")

    def test_router_paired_and_asymmetric_loss(self):
        from expansion.verify import verify_router
        for stage in ("dev", "webkb"):
            verify_router(stage)

    def test_natural_retrieval(self):
        from expansion.docs import retrieval
        ranks = retrieval.read(multihop.OUT / "retrieval.csv")
        self.assertEqual(len(ranks), 1169)
        self.assertEqual(sum(int(v["selected"]) for v in ranks), 220)
        self.assertEqual(sum(int(v["selected"]) and int(v["worst"]) <= 10 for v in ranks), 146)
        for row in retrieval.read(multihop.OUT / "retrieved_summary.csv"):
            self.assertLessEqual(int(row["joint"]), int(row["post"]))
            self.assertLessEqual(int(row["post"]), 146)
            self.assertAlmostEqual(float(row["joint_pct"]), 100*int(row["joint"])/220, places=5)

    def test_penalty(self):
        from expansion.penalty import threshold
        self.assertEqual(threshold(5, 2), 2.5)
        self.assertEqual(threshold(2, 0), "inf")
        self.assertEqual(threshold(0, 0), "no_change")
        with self.assertRaises(ValueError):
            threshold(-2, 1)


if __name__ == "__main__":
    unittest.main()

"""Unit and recorded-output checks for the secondary v0.4 selector."""
from collections import defaultdict
import csv
import json
import unittest

import hybrid4 as h


class SelectorTest(unittest.TestCase):
    def setUp(self):
        self.facts = [(0,"p",1),(0,"p",2),(1,"s",3),(2,"s",4)]
        self.ell = {(0,1):1.2,(0,2):0.7}
        self.k0 = {(0,1):0.1,(0,2):0.0}

    def pick(self):
        incoming = defaultdict(set)
        for u,r,v in self.facts:
            incoming[r,v].add(u)
        return h.resolve((0,"p","s"),h.index(self.facts),incoming,
                         h.graph(self.facts),self.k0,self.ell)

    def test_equal_anchors(self):
        ends, winners = self.pick()
        self.assertEqual(ends,[3,4])
        self.assertIsNone(winners["typed_degree"])
        self.assertEqual(winners["typed_gate"],4)
        self.assertEqual(winners["initial"],3)
        for rule in ("leaves","common","inverse"):
            self.assertIsNone(winners[rule])
        self.assertEqual(h.visible_set(ends,4,enumerate_all=True),{3,4})
        self.assertEqual(h.visible_set(ends,4),{4})
        self.assertEqual(h.visible_set(ends,None),{3,4})
        self.ell[(0,1)] = 0.7 + 1e-13
        self.assertIsNone(self.pick()[1]["typed_gate"])

    def test_precedence_and_zero_id(self):
        self.facts += [(5,"p",2),(1,"x",6),(1,"x",7)]
        _, winners = self.pick()
        self.assertEqual(winners["gate"],4)
        self.assertEqual(winners["typed_degree"],3)
        self.assertEqual(winners["typed_gate"],3)
        self.assertEqual(h.choose([(1,0),(2,9)],[2,1]),0)

    def test_controls(self):
        self.facts += [(4,"x",5)]
        _, winners = self.pick()
        self.assertEqual(winners["leaves"],4)
        self.assertEqual(winners["inverse"],4)
        self.facts += [(0,"x",3)]
        self.assertEqual(self.pick()[1]["common"],3)

    def test_abstention_and_duplicate_paths(self):
        self.facts += [(1,"s",8)]
        self.assertEqual(set(self.pick()[1].values()),{None})
        self.facts = [(0,"p",1),(0,"p",2),(1,"s",3),(2,"s",3)]
        self.assertEqual(set(self.pick()[1].values()),{3})
        self.facts = [(0,"p",1)]
        self.assertEqual(set(self.pick()[1].values()),{None})

    def test_bootstrap(self):
        r = h.paired([1,0],[.5,.5],[1,1],h.boot(2))
        self.assertEqual((r["delta"],r["lo"],r["hi"]),(0.,-50.,50.))
        no_sample = h.paired([0,0],[0,0],[0,0],h.boot(2))
        self.assertIsNone(no_sample["delta"])
        self.assertEqual(no_sample["draws_used"],0)


class SelectorOutputTest(unittest.TestCase):
    def test_reconstruct_primary_and_clean(self):
        with (h.OUT/"selector_effects.csv").open() as f:
            table = {(r["dataset"],r["mode"]):r for r in csv.DictReader(f) if r["rule"]=="typed_gate"}
        for ds in h.DATASETS:
            if not h.raw(ds).is_file():
                self.skipTest("Run python hybrid4.py to regenerate all per-query predictions first")
            rows = [json.loads(s) for s in h.raw(ds).read_text().splitlines()]
            self.assertEqual([r["seed"] for r in rows], list(h.SEEDS))
            for r in rows:
                clean = r["runs"]["clean"]
                for i in r["unique"]:
                    self.assertEqual(len({s[i] for s in clean["cases"].values()}),1)
                    self.assertIn(clean["cases"]["leiden"][i],"AC")
                for row in clean["multi"]:
                    self.assertTrue(set(row["available"]).issubset(row["gold"]))
                    self.assertEqual(h.visible_set(row["available"],row["typed_gate"],enumerate_all=True),
                                     set(row["available"]))
            for mode in ("cycle","random"):
                add = []
                for r in rows:
                    codes = r["runs"][mode]["cases"]
                    for i in r["focus"]:
                        if codes["typed_degree"][i]=="T":
                            add.append(codes["typed_gate"][i])
                        else:
                            self.assertEqual(codes["typed_degree"][i],codes["typed_gate"][i])
                ref = table[ds,mode]
                self.assertEqual(int(ref["tied"]),len(add))
                self.assertEqual(int(ref["correct"]),add.count("C"))
                self.assertEqual(int(ref["wrong"]),add.count("W"))
                self.assertAlmostEqual(float(ref["delta"]),
                                       50*(add.count("C") - add.count("W")) / int(ref["n"]))


if __name__=="__main__":
    unittest.main()

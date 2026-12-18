"""Run from root with python -m unittest -v tests.test_weight_transfer."""
import json
import unittest
import networkx as nx
import numpy as np
from hybrids.questions import read,quota
from transfer import fit,extract as x,evaluate as ev,stress,coverage


class TransferTests(unittest.TestCase):
    def test_new_graphs(self):
        for p,n,e,k in [("jupyter",306,586,977),("periodic",161,589,234),
                        ("congress",330,928,262),("penguins",286,651,440)]:
            f,q = x.load(p)
            g = x.c.graph(f)
            self.assertTrue(nx.is_connected(g))
            self.assertEqual((len(g),g.number_of_edges(),len(q)),(n,e,k))
            for seed in x.SEEDS:
                edits = stress.paired(f,q,seed)
                self.assertEqual(len(edits),12)
                ix = x.c.index(f+list(edits.values()))
                for key in edits:
                    paths = x.c.paths(ix,key)
                    self.assertIn(q[key],paths)
                    self.assertEqual(len(set(z for v,z in paths)),2)

    def test_masked_kernel(self):
        for graph in [nx.complete_graph(6),nx.path_graph(6),nx.wheel_graph(9),nx.star_graph(5)]:
            for v in graph:
                if graph.degree(v)<2:
                    continue
                a,b = list(graph[v])[:2]
                g = graph.copy()
                g.remove_edges_from([(v,a),(v,b)])
                mat = nx.to_numpy_array(g,nodelist=range(len(g)))
                d = mat.sum(1)
                mat /= np.maximum(1,d[:,None])
                mat[np.diag_indices(len(g))] = d==0
                walk = np.linalg.matrix_power((np.eye(len(g))+mat)/2,4)
                want = [walk[v,i]/d[i] if d[i] else 0 for i in (a,b)]
                np.testing.assert_allclose(x.masked(graph,v,a,b),want,atol=1e-12)

    def test_family_weights(self):
        rows = [dict(panel=p) for p in x.h.OLD]
        w = fit.weights(rows)
        self.assertAlmostEqual(sum(w),1)
        for r,v in zip(rows,w,strict=True):
            self.assertAlmostEqual(v,1/24 if r["panel"] in x.c.WEBKB else 1/8)

    def test_antisymmetry(self):
        params = json.loads((x.ROOT/"weights.json").read_bytes())
        for p in (*x.h.ALL,*x.FRESH):
            rows = x.dataset([p])[:12]
            rev = [{**r,**{m:-float(r[m]) for m in set(x.FEATURES+x.BASE)},
                    "target":r["target"]} for r in rows]
            a,b = dict(ev.margins(rows,params)),dict(ev.margins(rev,params))
            for m in a:
                np.testing.assert_array_equal(a[m],-b[m])

    def test_nesting(self):
        data = x.dataset(x.h.OLD)
        expected = json.loads((x.ROOT/"weights.json").read_bytes())
        got = fit.train(data)
        self.assertEqual(got["train_sha256"],expected["train_sha256"])
        for m,obj in got["models"].items():
            for fold,b in obj["fits"].items():
                saved = expected["models"][m]["fits"][fold]
                self.assertEqual(b["reg"],saved["reg"])
                np.testing.assert_allclose(b["coefficients"],saved["coefficients"],atol=1e-6)
        for row in data:
            if row["panel"] in x.c.WEBKB:
                row["target"] = str(-int(row["target"]))
        altered = fit.train(data)
        for m,obj in got["models"].items():
            self.assertEqual(obj["fits"]["WebKB"],altered["models"][m]["fits"]["WebKB"])

    def test_saved_results(self):
        params = json.loads((x.ROOT/"weights.json").read_bytes())
        records = [r for p in x.h.ALL+ev.PRIMARY+ev.EXTRA for r in ev.runs(p,params)]
        self.assertEqual(ev.previous_check(records),480)
        estimates,ci = ev.tables(records)
        for name,rows in [("results",estimates),("comparisons",ci)]:
            saved = read(x.ROOT/(name+".csv"))
            for line,calc in zip(saved,ev.rounded(rows),strict=True):
                for k,v in calc.items():
                    if isinstance(v,str):
                        self.assertEqual(line[k],v)
                    else:
                        self.assertAlmostEqual(float(line[k]),v,places=6)

    def test_negative_control(self):
        for p in (*x.h.ALL,*x.FRESH):
            rows = read(x.ROOT/"stress"/(p+".csv"))
            ix = {(int(r["seed"]),r["scenario"],r["method"]):(int(r["ok"]),int(r["bad"])) for r in rows}
            for seed in (x.h.SEEDS if p in x.h.ALL else x.SEEDS):
                self.assertEqual(ix[seed,"original","unique"][1],0)
                self.assertEqual(ix[seed,"reciprocal","unique"],(0,0))
                self.assertEqual(ix[seed,"reciprocal","sum_tv4"],ix[seed,"reciprocal","unique_then_tv"])
                for m in ("degree","min_subjects"):
                    ok,bad = ix[seed,"reciprocal",m]
                    self.assertEqual(ok,bad)

    def test_quota(self):
        self.assertEqual(quota([(0,.5)]*12),(3.,6))
        self.assertEqual(quota([(1,1)]*4+[(.1,1)]*4+[(.1,0)]*4),(5.,0))
        rows = coverage.summarize(read(x.ROOT/"common_runs.csv"))
        for r in rows:
            if r["coverage"]==0:
                self.assertEqual(r["masked_accuracy"],"")
        self.assertEqual(len(rows),24)


if __name__=="__main__":
    unittest.main()

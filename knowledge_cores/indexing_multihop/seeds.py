"""Leiden vs Leiden on weights exp(-score) (flow, kappa_16) at matched K, 10 seeds, paired."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import csv
from collections import defaultdict
import stage1b as s
from common import *
rows = []
for k in (5, 10):
    g = knn_graph(s.X, k); S = s.load_scores(k)
    for res in (1., 2., 4.):
        for seed in range(10):
            comms = nx.community.leiden_communities(g, resolution=res, seed=seed, theta=0.01, metric="modularity", weight=None)
            K = len(comms); lp = {v: min(gr) for gr in comms for v in gr}
            P = {"leiden": [lp[v] for v in range(s.n)],
                 "leiden_w_flow": s.leiden_w(g, S["flow"], K, seed),
                 "leiden_w_k16": s.leiden_w(g, S["k16"], K, seed)}
            for name, lab in P.items():
                mem = defaultdict(list)
                for v, l in enumerate(lab): mem[l].append(v)
                co, exp, lf = s.lift(lab)
                r = dict(knn=k, res=res, seed=seed, K=K, method=name, groups=len(mem), lift=round(lf, 3),
                         hop2_5=s.hop2(lambda kn, i: mem[lab[kn]], 5))
                rows.append(r); print(r, flush=True)
with open(s.OUT/"seeds.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)

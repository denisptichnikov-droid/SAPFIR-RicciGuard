"""Sensitivity of the Microsoft benchmark to different runs of the same generator.

Usage from the project root: python <this-file>.py
Read original CSV and (when present) runs.csv next to this file.
"""
import csv
import itertools
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path.cwd()))
import graphrag_surgery as gs

DEST = Path(__file__).resolve().parent
OLD = Path("results/graphrag/runs.csv")
NEW = DEST / "runs.csv"


def compare(panel, path):
    with path.open(encoding="utf-8", newline="") as src:
        data = list(csv.DictReader(src))
    runs = {(int(r["seed"]), r["method"]):r for r in data}
    seeds = sorted({s for s,m in runs})
    assert len(runs)==len(data)==len(seeds)*len(gs.METHODS)
    assert all(int(r["n"])==gs.COUNT for r in data)
    assert len(seeds) == 12
    weights = np.random.default_rng(41312).multinomial(12,[1/12]*12,size=10000)
    signs = np.asarray(list(itertools.product([-1,1],repeat=12)))
    pairs = [(m,"leiden") for m in gs.METHODS if m!="leiden"]
    pairs.extend((m+"_pre",m+"_matched") for m in gs.FILTERS)
    for method,baseline in pairs:
        for metric in ("joint","separated","post","clean"):
            left,right = [np.array([int(runs[s,m][metric]) for s in seeds])
                          for m in (method,baseline)]
            d = left-right
            scale = 100/(gs.COUNT*len(seeds))
            lo,hi = np.quantile((weights@d)*scale,[.025,.975])
            loo = (d.sum()-d)*100/(gs.COUNT*(len(seeds)-1))
            p = (np.abs(signs@d)>=abs(d.sum())).mean()
            yield dict(panel=panel,method=method,ref=baseline,metric=metric,
                       n=gs.COUNT*len(seeds),count=left.sum(),ref_count=right.sum(),
                       delta_pp=f"{d.sum()*scale:.6f}",lo_pp=f"{lo:.6f}",
                       hi_pp=f"{hi:.6f}",wins=(d>0).sum(),ties=(d==0).sum(),
                       losses=(d<0).sum(),loo_min_pp=f"{loo.min():.6f}",
                       loo_max_pp=f"{loo.max():.6f}",two_sided_sign_flip_p=f"{p:.6f}")


def overlap():
    graph = gs.graph_data()
    samples = [[q for seed in seeds for q in gs.sample(graph,seed)]
               for seeds in (gs.SEEDS,range(25013,25025))]
    for key,fn in [("edits",lambda u,v,z,w:gs.pair(u,w)),
                   ("ordered_support_paths",lambda u,v,z,w:(u,v,z)),
                   ("anchors",lambda u,v,z,w:u),
                   ("intermediates",lambda u,v,z,w:v)]:
        a,b = ({fn(*q) for q in panel} for panel in samples)
        yield dict(unit=key,original=len(a),repeat=len(b),intersection=len(a&b))


def write(name,rows):
    with (DEST / name).open("w",encoding="utf-8",newline="") as dest:
        out=csv.DictWriter(dest, rows[0],lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


if __name__=="__main__":
    rows=list(compare("original",OLD))
    if NEW.exists():
        rows.extend(compare("repeat",NEW))
    write("sensitivity.csv",rows)
    write("overlap.csv",list(overlap()))

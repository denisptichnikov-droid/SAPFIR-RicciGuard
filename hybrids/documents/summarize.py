"""Recompute paired MultiHop-RAG estimates from compact per-question outcomes."""
import csv
from io import StringIO
import argparse

import numpy as np

from hybrids.documents.benchmark import DENSITIES, FIELDS, HERE, ROOT, decode, load, read, write

BASELINE = ROOT/"mixing/docs/summary.csv"
MATCH = dict(leiden="leiden", betweenness="betweenness", jaccard="jaccard",
             w4="t4", w16="t16", tv16="tv16")
DRAWS = 10_000


def fmt(x):
    return round(float(x),6)


def observed():
    rows = read(HERE/"outcomes.csv")
    methods = [r["method"] for r in rows]
    assert len(set(methods)) == len(methods)
    flags = {k:np.stack([decode(r[k]) for r in rows],axis=2) for k in FIELDS}
    flags["joint"] = flags["post"]*flags["separated"]
    flags["lost"] = flags["clean"]*(1-flags["post"])
    assert np.all((flags["joint"] == flags["reverse_joint"]) | flags["changed"])
    return methods,flags


def estimate():
    panels = load()
    methods, data = observed()
    views = {"top10":np.array([p["hit"] for p in panels]), "given":np.ones(len(panels))}
    summary, intervals = [],[]
    weights = np.random.default_rng(864159).multinomial(
        len(panels),[1/len(panels)]*len(panels),size=DRAWS)/len(panels)
    for view,hits in views.items():
        scores = {k:100*x*hits[:,None,None] for k,x in data.items() if k!="changed"}
        # Every question contributes its whole five-density trajectory.
        levels = scores["joint"].mean(axis=1)
        means = levels.mean(axis=0)
        boot = weights @ levels
        for ref in ("betweenness","leiden","w4","w16","tv4"):
            j = methods.index(ref)
            deltas = means-means[j]
            draws = boot-boot[:,j,None]
            radius = np.percentile(np.max(np.abs(draws-deltas),axis=1),95)
            for i, method in enumerate(methods):
                if method==ref:
                    continue
                lo,hi = np.percentile(draws[:,i],[2.5,97.5])
                diffs = scores["joint"][:,:,i]-scores["joint"][:,:,j]
                intervals.append(dict(view=view,method=method,ref=ref,delta=fmt(deltas[i]),
                                      lo=fmt(lo),hi=fmt(hi),family_lo=fmt(deltas[i]-radius),
                                      family_hi=fmt(deltas[i]+radius),
                                      wins=int((diffs>0).sum()),losses=int((diffs<0).sum())))
        for density in ("all",*DENSITIES):
            band = slice(None) if density=="all" else [DENSITIES.index(density)]
            count = len(panels)*(len(DENSITIES) if density=="all" else 1)
            for i, method in enumerate(methods):
                totals = {k:fmt(x[:,band,i].mean()) for k,x in scores.items()}
                changed = np.sum(data["changed"][:,band,i]*hits[:,None])
                joint = scores["joint"][:,band,i].sum()/100
                summary.append(dict(view=view,edges=density,method=method,n=count,
                                    available=int(hits.sum()*count/len(panels)),
                                    joint_count=int(joint),**totals,
                                    changed_count=int(changed)))
    return summary,intervals


def check_summary(summary):
    old = {(r["view"],r["edges"],r["method"]):r for r in read(BASELINE)}
    matched = 0
    for r in summary:
        assert r["joint_count"] <= r["available"] <= r["n"]
        assert r["joint"] <= min(r["post"],r["separated"])
        if r["method"] not in MATCH:
            continue
        key = r["view"],str(r["edges"]),MATCH[r["method"]]
        for field in ("clean","post","lost","joint","joint_count","separated"):
            assert abs(float(old[key][field])-float(r[field])) < 1e-6,(key,field,old[key],r)
        matched+=1
    assert matched==2*(len(DENSITIES)+1)*len(MATCH)
    return matched


def run(check=True):
    summary,intervals = estimate()
    matched = check_summary(summary)
    for filename,rows in [("summary.csv",summary),("contrasts.csv",intervals)]:
        path = HERE/filename
        if not check:
            write(path,rows)
        output = StringIO()
        w = csv.DictWriter(output,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        assert path.read_text(encoding="utf-8")==output.getvalue()
    return matched


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    print("Previously published rows verified:",run(parser.parse_args().check))

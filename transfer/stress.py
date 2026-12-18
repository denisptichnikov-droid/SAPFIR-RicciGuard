"""Exploratory paired reverse insertion test after the primary evaluation.

Two designs with 12 insertions and the same seeds. The reciprocal design
draws six pairs, so its targets may differ from the original sample.
Comparisons of methods are paired within each design.
"""
from collections import defaultdict, Counter
import json
import random
import sys
import numpy as np
from expansion import cases as c
from hybrids.questions import write,read
from hybrids.prepare import prices
from transfer.evaluate import margins,PRIMARY,EXTRA,POOLS,weights
from transfer.extract import ROOT,load,SEEDS,features,h

def paired(facts,qs,seed):
    """Keep 12 edges, with 6 reciprocal pairs; no duplicate undirected link."""
    rng = random.Random(seed)
    edges = {c.pair(x,y) for x,r,y in facts}
    subjects,changes = set(),{}
    keys = list(qs)
    rng.shuffle(keys)
    for k in keys:
        u,r,s = k
        if u in subjects:
            continue
        v,z = qs[k]
        donors = [a for a in qs if a[1:]==(r,s) and a[0]!=u and a[0] not in subjects and qs[a][1]!=z]
        rng.shuffle(donors)
        for other in donors:
            w,y = qs[other]
            trial = changes|{k:(v,s,y),other:(w,s,z)}
            additions = {c.pair(x,t) for x,_,t in trial.values()}
            if len(additions)!=len(trial) or edges & additions or any(a==b for a,b in additions):
                continue
            ix = c.index(facts+list(trial.values()))
            def valid(key):
                ps = c.paths(ix,key)
                return (len(ps)==2 and len({a for a,b in ps})==1 and len({b for a,b in ps})==2
                        and all(len({key[0],a,b})==3 for a,b in ps))
            if all(valid(key) for key in trial):
                changes = trial
                subjects.update((u,other[0]))
                break
        if len(changes)==12:
            break
    assert len(changes)==12, (seed,len(changes))
    assert Counter((k[2],qs[k][1]) for k in changes)==Counter((s,y) for v,s,y in changes.values())
    return changes


def evaluate(panel,seed,facts,qs,params,symmetric):
    edits = paired(facts,qs,seed) if symmetric else c.batches(facts,qs,seed)["second"]
    obs = facts+list(edits.values())
    subj = Counter((s,y) for v,s,y in obs)
    ix,g = c.index(obs),c.graph(obs)
    raw = prices(obs,qs)
    rows,counts,labels = [],[],[]
    for key in edits:
        (v,a),(w,b) = c.paths(ix,key)
        assert v==w and a!=b
        y = 1 if qs[key][1]==a else -1
        labels.append(y)
        s = key[2]
        degree = subj[s,b]-subj[s,a]
        witness = int(subj[s,a]==1)-int(subj[s,b]==1)
        assert witness*y>=0  # fake answer also occurs in the donor's original fact
        counts.append([degree,witness])
        rows.append(dict(panel=panel,**features(g,raw,key[0],v,a,b)))
    scores = dict(margins(rows,params))
    scores["min_subjects"],scores["unique"] = np.array(counts).T
    scores["unique_then_tv"] = np.where(scores["unique"]!=0,scores["unique"],scores["sum_tv4"])
    out = []
    for m,score in scores.items():
        d = np.sign(score)*labels
        if symmetric and m in ("degree","min_subjects","unique"):
            assert np.all(d[::2]+d[1::2]==0)
        out.append(dict(panel=panel,seed=seed,scenario="reciprocal" if symmetric else "original",
                        method=m,ok=int((d>0).sum()),bad=int((d<0).sum())))
    return out


def run(panel):
    params = json.loads((ROOT/"weights.json").read_bytes())
    facts,qs = load(panel)
    data = []
    for s in (h.SEEDS if panel in h.ALL else SEEDS):
        for mode in (False,True):
            data += evaluate(panel,s,facts,qs,params,mode)
    path = ROOT/"stress"
    path.mkdir(exist_ok=True)
    write(path/(panel+".csv"),data)
    print(panel,len(data),flush=True)


def summarize():
    by = defaultdict(list)
    panels = h.ALL+PRIMARY+EXTRA
    for p in panels:
        for r in read(ROOT/"stress"/(p+".csv")):
            by[p,r["scenario"],r["method"]].append([int(r["ok"]),int(r["bad"])])
    rows = []
    rng = np.random.default_rng(5507)
    for name,pool in {**{p:(p,) for p in panels},**POOLS}.items():
        w = weights([dict(panel=p) for p in pool])
        for sc in ("original","reciprocal"):
            for m in sorted(set(k[2] for k in by)):
                ok,bad = sum(q*np.mean(by[p,sc,m],axis=0) for q,p in zip(w,pool,strict=True))*100/12
                sims = 0.
                for q,p in zip(w,pool,strict=True):
                    x = np.array(by[p,sc,m])-np.array(by[p,sc,"sum_tv4"])
                    idx = rng.integers(len(x),size=(10000,len(x)))
                    sims += q*(x[:,0]-x[:,1])[idx].mean(1)*100/12
                lo,hi = np.percentile(sims,[2.5,97.5])
                rows.append(dict(group=name,scenario=sc,method=m,second_u1=round(ok-bad,7),
                                 ok=round(ok,7),bad=round(bad,7),coverage=round(ok+bad,7),
                                 vs_tv4_lo95=round(lo,7),vs_tv4_hi95=round(hi,7)))
    write(ROOT/"stress_results.csv",rows)


if __name__=="__main__":
    if sys.argv[1:]==["--summary"]:
        summarize()
    else:
        for name in (sys.argv[1:] or (*h.ALL,*PRIMARY,*EXTRA)):
            run(name)
        if not sys.argv[1:]:
            summarize()

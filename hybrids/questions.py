"""Evaluate the same paths across all metrics, with blind routing before scoring."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import sys

import networkx as nx
import numpy as np

from expansion import cases as c
from hybrids.geometry import NAMES
from hybrids.panels import HERE,ALL,SEEDS,load
from hybrids.prepare import prices

EDGE = (*NAMES,"jaccard","betweenness")
ADD = ("geo4","w4","w16","w96","tv4","fisher4","diff4","local","tv_fisher")
METHODS = ("subjects","popular","peer","peer_geo",*EDGE,*("sum_"+s for s in ADD))


class Support:
    """Leave the predicted relation out, then pool facts of nearby *other* origins."""
    def __init__(self,obs):
        self.obs = obs
        self.subjects = defaultdict(set)
        self.objects = c.index(obs)
        for u,r,v in obs:
            self.subjects[r,v].add(u)
        self.nodes = sorted(c.graph(obs))
        self.pos = {u:i for i,u in enumerate(self.nodes)}
        self.memo = {}

    def evidence(self,s,v,z):
        if s not in self.memo:
            h = c.graph([e for e in self.obs if e[1]!=s])
            h.add_nodes_from(self.nodes)
            a = nx.to_numpy_array(h,nodelist=self.nodes)
            d = a.sum(1)
            p = a/np.maximum(d[:,None],1)
            p[np.diag_indices(len(a))] = d==0
            self.memo[s] = .15*np.linalg.inv(np.eye(len(p))-.85*p)
        row = self.memo[s][self.pos[v]]
        return round(sum(row[self.pos[x]]/len(self.objects[x,s])
                         for x in sorted(self.subjects[s,z]-{v})),12)


def costs(support,raw,key,ps):
    u,r,s = key
    base = [len(support.subjects[r,v]) for v,z in ps]
    if len({v for v,z in ps})>1:
        return dict.fromkeys(METHODS,base)
    out = {"subjects":base,
           "popular":[-len(support.subjects[s,z]) for v,z in ps],
           "peer":[-support.evidence(s,v,z) for v,z in ps]}
    for m in EDGE:
        pairs = [(raw[m][c.pair(u,v)],raw[m][c.pair(v,z)]) for v,z in ps]
        out[m] = [max(x,y) for x,y in pairs]
        if m in ADD:
            out["sum_"+m] = [round(x+y,12) for x,y in pairs]
    out["peer_geo"] = [round(x*(1+neg),12) for x,neg in zip(out["geo4"],out["peer"],strict=True)]
    return out


def quota(trials,k=6):
    """Expected number correct at a fixed quota, exchangeable boundary ties."""
    margin = sorted((x for x,y in trials),reverse=True)[k-1]
    hard = [y for x,y in trials if x>margin]
    boundary = [y for x,y in trials if x==margin]
    free = k-len(hard)
    return sum(hard)+free*sum(boundary)/len(boundary),free if margin==0 else 0


def score(facts,qs,edits,mode):
    obs = facts+list(edits.values())
    sup = Support(obs)
    raw = prices(obs,qs)
    tally = {m:Counter() for m in METHODS}
    trials = {m:[] for m in METHODS}
    unique = 0
    for key,(v,z) in qs.items():
        ps = c.paths(sup.objects,key)
        if len({y for x,y in ps})==1:
            assert key not in edits
            unique += 1
            continue
        if key in edits:
            assert len(ps)==2 and len({w for w,_ in ps})==(1 if mode=="second" else 2)
        table = costs(sup,raw,key,ps)
        for m,levels in table.items():
            best = min(levels)
            answers = {y for (w,y),val in zip(ps,levels,strict=True) if val==best}
            ok = answers=={z}
            row = tally[m]
            row["post"]+=ok
            if key not in edits:
                continue
            margin = round(abs(levels[0]-levels[1]),12)
            assert bool(margin)==(len(answers)==1)
            wrong = not ok and len(answers)==1
            row["ok"]+=ok
            row["bad"]+=wrong
            row["stable"]+=(int(ok)-int(wrong)) if margin>1e-8 else 0
            trials[m].append((margin,float(ok) if margin else .5))
    for m,row in tally.items():
        row["post"]+=unique
        assert len(trials[m])==len(edits)==12
        if mode=="swap":
            assert row["ok"]==row["bad"]
        row["quota"],row["guessed"] = quota(trials[m])
    return tally


def batch(key):
    panel,seed = key
    f,q = load(panel)
    plan = c.batches(f,q,seed)
    assert plan["first"].keys()==plan["second"].keys()
    left = score(f,q,plan["first"],"first")
    right = score(f,q,plan["second"],"second")
    swap = score(f,q,c.batches(f,q,seed,swap=True)["swap"],"swap")
    rows = []
    for m in METHODS:
        x,y,z = left[m],right[m],swap[m]
        assert (x["ok"],x["bad"])==(left["subjects"]["ok"],left["subjects"]["bad"])
        rows.append(dict(panel=panel,seed=seed,method=m,n=len(q),first_ok=x["ok"],
                         first_bad=x["bad"],second_ok=y["ok"],second_bad=y["bad"],
                         first_post=x["post"],second_post=y["post"],
                         stable=x["stable"]+y["stable"],ok6=y["quota"],guess6=y["guessed"],
                         swap_ok=z["ok"],swap_bad=z["bad"]))
    return rows


def write(path,rows):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


if __name__=="__main__":
    jobs = [(p,s) for p in ALL for s in SEEDS]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 2) as pool:
        results = [r for batch_rows in pool.map(batch,jobs) for r in batch_rows]
    write(HERE/"runs.csv",results)
    print(len(results),"paired rows,",len(METHODS),"methods")

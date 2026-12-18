"""Rebuild paired features. Keys and answers are not part of the estimator."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from expansion import cases as c
from hybrids import panels as h
from hybrids.questions import write, read
from hybrids.prepare import prices

ROOT = Path(__file__).resolve().parent
PRIMARY = ("jupyter", "periodic")
FRESH = {
    "penguins": "d0f90375f265737e0df32c6db86a1a9647f31e8df61013262a860ac8c7425500",
    "congress": "edeeebb05f6fa7ad8415e3f98ad29a92e838e2b54a1c8361e6ca5c04a83a6d46",
    "jupyter": "e2472444d8603e42051a5e0d3529251391fd0fc29c32a5b38bde5c7d48f8c84c",
    "periodic": "5c2fc2fb228736d9db329bb90e3a8cda7b2e5349c19a7faa0eb3ee6697a69293",
}
SEEDS = tuple(range(48101,48133))
GEO = ("w4","w16","w_contrast","tv4","tv16","fisher4","diff4","resistance","local")
FEATURES = (*GEO,"degree","masked")
BASE = ("sum_tv4","w_contrast_max","sum_w4","geo4_max","degree_cost","masked_cost")


def load(panel):
    if panel in h.ALL:
        return h.load(panel)
    data = (ROOT / panel / (panel+".json")).read_bytes()
    if sha256(data).hexdigest()!=FRESH[panel]:
        raise ValueError(f"{panel}: wrong frozen projection")
    obj = json.loads(data)
    facts = sorted(map(tuple,obj["facts"]))
    assert obj["name"]==panel and len(facts)==len(set(facts))
    assert all(x!=y for x,r,y in facts)
    return facts,c.questions(facts,obj["schemas"])


def masked(g,v,a,b):
    """Two disputed links are both absent throughout the walk."""
    assert len({v,a,b})==3 and g.has_edge(v,a) and g.has_edge(v,b)
    forbidden = {c.pair(v,a),c.pair(v,b)}
    def deg(u):
        return g.degree(u) - (2 if u==v else int(u in (a,b)))
    p = {v:1.}
    for _ in range(4):
        q = defaultdict(float)
        for x in sorted(p):
            d = deg(x)
            mass = p[x]
            q[x] += mass/2 if d else mass
            for y in g[x]:
                if c.pair(x,y) not in forbidden:
                    q[y] += mass/(2*d)
        p = q
    return tuple(round(p[z]/deg(z),12) if deg(z) else 0. for z in (a,b))


def contrast(left,right):
    return (right-left)/(abs(left)+abs(right)+1e-10)


def features(g,raw,u,v,a,b):
    """Positive score prefers left. No labels, target membership or fit statistics."""
    out = {}
    e0,ea,eb = c.pair(u,v),c.pair(v,a),c.pair(v,b)
    for m in GEO:
        out[m] = contrast(raw[m][ea],raw[m][eb])
    da,db = g.degree(a),g.degree(b)
    ka,kb = masked(g,v,a,b)
    out.update(degree=contrast(da,db), masked=contrast(-ka,-kb),
               degree_cost=db-da, masked_cost=round(ka-kb,12), leaf=int(min(da,db)==1))
    for m in ("w_contrast","geo4","tv4","w4"):
        x,y,z = [raw[m][e] for e in (e0,ea,eb)]
        if m in ("tv4","w4"):
            out["sum_"+m] = round(round(x+z,12)-round(x+y,12),12)
        else:
            out[m+"_max"] = round(max(x,z)-max(x,y),12)
    return out


def first(facts,qs,edits):
    obs = facts+list(edits.values())
    ix = c.index(obs)
    subs = defaultdict(set)
    for u,r,v in obs:
        subs[r,v].add(u)
    signs = {}
    for key in edits:
        (v,x),(w,y) = c.paths(ix,key)
        assert v!=w and x!=y
        u,r,s = key
        diff = len(subs[r,w])-len(subs[r,v])
        signs[key] = (int(diff>0)-int(diff<0))*(1 if qs[key][1]==x else -1)
    return signs


def rows_for(panel,seed):
    facts,qs = load(panel)
    plan = c.batches(facts,qs,seed)
    assert plan["first"].keys()==plan["second"].keys() and len(plan["first"])==12
    signs = first(facts,qs,plan["first"])
    swap = first(facts,qs,c.batches(facts,qs,seed,swap=True)["swap"])
    assert len(swap)==12 and sum(swap.values())==0
    obs = facts+list(plan["second"].values())
    g,ix = c.graph(obs),c.index(obs)
    raw = prices(obs,qs)
    rows = []
    for key in plan["second"]:
        (v,a),(w,b) = c.paths(ix,key)
        assert v==w and a!=b
        x = features(g,raw,key[0],v,a,b)
        reverse = features(g,raw,key[0],v,b,a)
        assert all(reverse[m]==-x[m] for m in FEATURES+BASE)
        y = 1 if qs[key][1]==a else -1
        assert qs[key][1] in (a,b)
        uid = sha256(repr(key).encode()).hexdigest()[:16]
        rows.append(dict(panel=panel,seed=seed,uid=uid,first=signs[key],target=y,**x))
    return rows


def extract(panel):
    seeds = h.SEEDS if panel in h.ALL else SEEDS
    rows = [r for seed in seeds for r in rows_for(panel,seed)]
    folder = ROOT/"pairs"
    folder.mkdir(exist_ok=True)
    write(folder/(panel+".csv"),rows)
    print(panel,len(rows),flush=True)


def dataset(panels):
    rows = []
    for p in panels:
        part = read(ROOT/"pairs"/(p+".csv"))
        seeds = h.SEEDS if p in h.ALL else SEEDS
        assert [int(r["seed"]) for r in part]==[s for s in seeds for _ in range(12)]
        assert all(r["panel"]==p for r in part)
        rows.extend(part)
    return rows


if __name__=="__main__":
    for name in (sys.argv[1:] or (*h.ALL,*FRESH)):
        extract(name)

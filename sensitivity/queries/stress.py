"""Post-selection diagnostic for t=96. Prefixes use the very same sources and seeds."""
import sys
import numpy as np
from expansion import cases as c
from expansion.benchmark import write
from sensitivity.insertions import experiment as ins
from sensitivity.insertions.summarize import expand, read
from sensitivity.queries.evaluate import OUT, ALL
from sensitivity.queries.extra import CACHE, subset, wanted
from sensitivity.queries.long import tv
from sensitivity.queries.summarize import groups, BOOT

NEW=("route_t96","route_tv96")
BASE=("route_t16","route_t24","route_adaptive","subjects","route_popular_end")
BUDGETS=(4,8,12,16)


def generate(p,seed):
    clean,qs=c.load(p)
    full=c.batches(clean,qs,seed,limit=max(BUDGETS))["second"]
    assert len(full)==max(BUDGETS)
    for k in BUDGETS:
        edits=dict(list(full.items())[:k])
        facts=clean+list(edits.values())
        h=c.graph(facts)
        ix=c.index(facts)
        edges=wanted(qs,ix)
        scores = subset(h,edges,(96,))[96]
        variation = next(v for _,t,v in tv(h,edges) if t==96)
        costs={e:{NEW[0]:scores[e], NEW[1]:variation[e]} for e in edges}
        for m in NEW:
            good=bad=total=core=0
            for key,(_,z) in qs.items():
                ps=c.paths(ix,key)
                if len(ps)==1:
                    total+=1
                    continue
                assert len({v for v,_ in ps})==1
                answer=ins.decide(key,ps,m,{},costs)[0]
                total+=int(answer==z)
                if key in edits:
                    ok=answer==z
                    wrong=answer is not None and not ok
                    good+=ok
                    bad+=wrong
                    if key in list(edits)[:4]:
                        core+=int(ok)-int(wrong)
            yield dict(panel=p,seed=seed,method=m,goals=k,n=len(qs),mode="second",
                       correct=good,wrong=bad,overall=total,core=core)


def aggregate(rows):
    initial=list(expand(read(ins.HERE/"runs.csv")))
    vals={(r["panel"],int(r["seed"]),int(r["goals"]),r["method"],r["mode"]):r
          for r in initial+rows}
    for ref in read(OUT/"long_runs.csv"):
        if int(ref["t"])!=96:
            continue
        r=vals[ref["panel"],int(ref["seed"]),12,NEW[int(ref["kind"]=="tv")],"second"]
        assert all(int(r[k])==int(ref[k]) for k in ("correct","wrong"))
        assert int(r["overall"])==int(ref["post"])
    def counts(p,s,k,m):
        left=vals[p,s,k,"subjects","first"]
        right=vals[p,s,k,m,"second"]
        def rate(r):
            a,b=int(r["correct"]),int(r["wrong"])
            core=int(r["core"]) if "core" in r else int(r["core_correct"])-int(r["core_wrong"])
            return np.array([a/k,b/k,(a-b)/k,core/4,int(r["overall"])/int(r["n"])])
        return (rate(left)+rate(right))*50
    names=(*NEW,*BASE)
    x=np.array([[[[counts(p,s,k,m) for m in names] for k in BUDGETS]
                 for s in c.SEEDS] for p in ALL])
    n=len(c.SEEDS)
    w=np.random.default_rng(180417).multinomial(n,[1/n]*n,size=(len(ALL),BOOT))/n
    draws=w@x[:,:,:,:,2].reshape(len(ALL),n,-1)
    for label,wt in groups():
        if label in ALL:
            continue
        mean=np.einsum("p,pskmu->kmu",wt,x)/n
        boot=np.einsum("p,pbj->bj",wt,draws).reshape(BOOT,len(BUDGETS),len(names))
        for i,k in enumerate(BUDGETS):
            for j,m in enumerate(names):
                v=mean[i,j]
                d=boot[:,i,0]-boot[:,i,j]
                lo,hi=np.percentile(d,[2.5,97.5])
                yield dict(group=label,budget=k,method=m,
                           **{name:round(y,6) for name,y in zip(("correct","wrong","u1","core4","post"),v)},
                           delta_96_minus_method=round(mean[i,0,2]-v[2],6),lo=round(lo,6),hi=round(hi,6))


if __name__=="__main__":
    if len(sys.argv)>1:
        offset,stride=map(int,sys.argv[1:])
        jobs=[(p,seed) for seed in c.SEEDS for p in ALL]
        CACHE.mkdir(parents=True,exist_ok=True)
        write(CACHE/f"stress{offset}.csv",[r for p,s in jobs[offset::stride] for r in generate(p,s)])
    else:
        rows=[r for i in range(3) for r in read(CACHE/f"stress{i}.csv")]
        write(OUT/"stress_runs.csv",rows)
        write(OUT/"stress.csv",aggregate(rows))

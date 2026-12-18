"""Exploratory extension beyond the original grid's upper boundary of 32."""
import csv
import sys
import networkx as nx
import numpy as np
from expansion import cases as c
from expansion.benchmark import write
from sensitivity.queries.evaluate import ALL, OUT, fixed_count
from sensitivity.queries.extra import CACHE, subset, wanted
from sensitivity.queries.summarize import groups, SCALES, BOOT

GRID=(32,48,64,96,128)


def tv(g,edges):
    nodes=sorted(g)
    pos={v:i for i,v in enumerate(nodes)}
    a=nx.to_scipy_sparse_array(g,nodelist=nodes,dtype=float,weight=None,format="csr")
    p=a.multiply(1/np.asarray(a.sum(axis=1)).reshape(-1,1)).tocsr()
    mat=np.eye(len(nodes))
    for t in range(1,max(GRID)+1):
        mat=(mat+p@mat)/2
        if t in (16,*GRID):
            yield "tv",t,{(u,v):round(float(np.abs(mat[pos[u]]-mat[pos[v]]).sum())/2,12)
                          for u,v in edges}


def batch(p,seed):
    clean,qs,edits=c.case(p,seed,"second")
    facts=clean+list(edits.values())
    ix=c.index(facts)
    edges=wanted(qs,ix)
    raw=subset(c.graph(facts),edges,GRID)
    for kind,t,values in [*(("w1",t,raw[t]) for t in GRID),*tv(c.graph(facts),edges)]:
        def cost(u,v,z):
            return max(values[c.pair(u,v)],values[c.pair(v,z)])
        total=0
        margins=[]
        for key,(v,z) in qs.items():
            ps=c.paths(ix,key)
            assert all(w==v for w,_ in ps)
            if len(ps)==1:
                total+=1
                continue
            u=key[0]
            alternatives=[cost(u,w,x) for w,x in ps if x!=z]
            delta=round(min(alternatives)-cost(u,v,z),12)
            total+=int(delta>0)
            if key in edits:
                margins.append(delta)
        assert len(margins)==12
        diff=np.array(margins)
        good,guesses=fixed_count([(abs(v),.5 if v==0 else float(v>0)) for v in margins],6)
        yield dict(panel=p,seed=seed,kind=kind,t=t,n=len(qs),post=total,correct=int((diff>0).sum()),
                   wrong=int((diff<0).sum()),ties=int((diff==0).sum()),ok6=good,guess6=guesses,
                   tiny=int(((abs(diff)>0)&(abs(diff)<=1e-8)).sum()),
                   stable_net=int((diff>1e-8).sum()-(diff < -1e-8).sum()))


def summary(rows,base):
    old={(r["panel"],int(r["seed"]),r["mode"],r["method"]):r for r in base}
    names=[("w1",t) for t in GRID]+[("tv",t) for t in (16,*GRID)]
    data=np.full((len(ALL),len(c.SEEDS),len(names),9),np.nan)
    for r in rows:
        p,s,t=r["panel"],int(r["seed"]),int(r["t"])
        left=old[p,s,"first","route_t32"]
        good,bad,ties,tiny,post,stable=(int(r[k]) for k in ("correct","wrong","ties","tiny","post","stable_net"))
        if (r["kind"],t) in [("w1",32),("tv",16)]:
            right=old[p,s,"second","route_t32" if t==32 else "route_tv16"]
            assert [good,bad,post]==[int(right[k]) for k in ("correct","wrong","post")]
        a,b=int(left["correct"]),int(left["wrong"])
        data[ALL.index(p),c.SEEDS.index(s),names.index((r["kind"],t))]=[
            (a+good)/24,(b+bad)/24,(a-b+good-bad)/24,(a-b+stable)/24,
            ties/12,tiny/12,(post+int(left["post"]))/(2*int(r["n"])),
            float(r["ok6"])/6,float(r["guess6"])/6]
    assert np.isfinite(data).all()
    for label,w in groups():
        x=100*np.einsum("p,pstd->td",w,data)/len(c.SEEDS)
        for (kind,t),row in zip(names,x):
            yield dict(group=label,kind=kind,t=t,**{k:round(z,6) for k,z in zip(
                ("correct","wrong","u1","u1_tol_1e8","second_tie","second_tiny","post",
                 "second_acc_at_half","second_guess_at_half"),row)})


def contrasts(rows,base):
    """Paired differences and a max-deviation band for the W1 search."""
    net={(r["panel"],int(r["seed"]),r["mode"],r["method"]):int(r["correct"])-int(r["wrong"])
         for r in base}
    name=lambda t:"route_t"+str(t)
    for r in rows:
        m=name(r["t"]) if r["kind"]=="w1" else "route_tv"+str(r["t"])
        key=(r["panel"],int(r["seed"]),"second",m)
        value=int(r["correct"])-int(r["wrong"])
        assert key not in net or net[key]==value
        net[key]=value
    series=(*SCALES,*(name(t) for t in GRID[1:]))
    pairs=[(m,name(16)) for m in series if m!=name(16)]
    count=len(pairs)
    pairs.extend((name(t),"route_tv"+str(t)) for t in (16,*GRID))
    pairs.extend((name(96),r) for r in ("subjects","route_adaptive",name(64),name(128)))
    diff=np.array([[[100*(net[p,s,"second",a]-net[p,s,"second",b])/24 for a,b in pairs]
                    for s in c.SEEDS] for p in ALL])
    n=len(c.SEEDS)
    w=np.random.default_rng(180417).multinomial(n,[1/n]*n,size=(len(ALL),BOOT))/n
    draws=w@diff
    for label,wt in groups():
        if label in ALL:
            continue
        mu=np.einsum("p,psk->k",wt,diff)/n
        boot=np.einsum("p,pbk->bk",wt,draws)
        radius=np.percentile(np.max(abs(boot[:,:count]-mu[:count]),axis=1),95)
        for j,(a,b) in enumerate(pairs):
            lo,hi=np.percentile(boot[:,j],[2.5,97.5])
            yield dict(group=label,method=a,reference=b,delta=round(mu[j],6),
                       lo=round(lo,6),hi=round(hi,6),
                       grid_lo=round(mu[j]-radius,6) if j<count else "",
                       grid_hi=round(mu[j]+radius,6) if j<count else "")


def read(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


if __name__=="__main__":
    if len(sys.argv)>1:
        offset,stride=map(int,sys.argv[1:])
        jobs=[(p,seed) for p in ALL for seed in c.SEEDS]
        CACHE.mkdir(parents=True,exist_ok=True)
        write(CACHE/f"long{offset}.csv",[r for p,s in jobs[offset::stride] for r in batch(p,s)])
    else:
        rows=[r for i in range(2) for r in read(CACHE/f"long{i}.csv")]
        write(OUT/"long_runs.csv",rows)
        base=read(OUT/"runs.csv")
        write(OUT/"long.csv",summary(rows,base))
        write(OUT/"long_contrasts.csv",contrasts(rows,base))

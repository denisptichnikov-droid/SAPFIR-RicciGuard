"""Check late diffusion on the document task as well. Paired per question."""
import csv
import sys
import networkx as nx
import numpy as np
from sensitivity.docs import experiment as d
from sensitivity.docs.summarize import views
from sensitivity.queries.extra import subset

TIMES=(16,32,64,96,128)


def partition(g,seed):
    k=d.groups(d.leiden(g,seed))
    filters={}
    for t,score in subset(g,sorted(g.edges),TIMES).items():
        e=min(score,key=lambda a:(-score[a],a))
        if e not in filters:
            h=g.copy()
            h.remove_edge(*e)
            filters[e]=d.leiden(h,seed)
        yield t,"filter",filters[e],len(set(score.values()))==1
        direct=d.cut(g,score,k)
        assert d.groups(direct)==k
        yield t,"fixed",direct,len(set(score.values()))==1


def evaluate(p):
    u,v=p["support"]
    x,y=p["add"]
    seed=921000+p["id"]
    for m in d.DENSITIES:
        g=nx.empty_graph(10)
        g.add_edges_from(divmod(e,10) for e in p["rank"][:m])
        h=g.copy()
        h.add_edge(x,y)
        for before,after in zip(partition(d.unit_graph(g),seed),partition(d.unit_graph(h),seed),strict=True):
            t,method,a,_=before
            s,mode,b,flat=after
            assert (t,method)==(s,mode)
            yield dict(id=p["id"],m=m,t=t,method=method,clean=int(a[u]==a[v]),
                       post=int(b[u]==b[v]),joint=int(b[u]==b[v] and b[x]!=b[y]),flat=int(flat))


def read(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def aggregate(rows,panels):
    by_key={(int(r["id"]),int(r["m"]),int(r["t"]),r["method"]):r for r in rows}
    assert len(by_key)==len(rows)==len(panels)*len(d.DENSITIES)*len(TIMES)*2
    old={(r["view"],r["method"]):r for r in read(d.HERE/"mean.csv")}
    cols=("clean","post","joint","flat")
    resamples=np.random.default_rng(11621).multinomial(len(panels),[1/len(panels)]*len(panels),10000)
    for view,hits in views(panels).items():
        for method in ("filter","fixed"):
            for t in TIMES:
                values=np.array([[[int(by_key[p["id"],m,t,method][col]) for col in cols]
                                  for m in d.DENSITIES] for p in panels])
                rates=100*values.mean(1)*hits[:,None]
                point=rates.mean(0)
                if t==16:
                    ref=rates[:,2]
                    orig=old[view,f"t16_{method}"]
                    for pos,col in enumerate(cols[:3]):
                        assert abs(float(orig[col+"_pct"])-point[pos]) < .00006
                delta=rates[:,2]-ref
                lo,hi=np.percentile(resamples@delta/len(hits),[2.5,97.5])
                yield dict(view=view,method=method,t=t,clean=round(point[0],6),post=round(point[1],6),
                           joint=round(point[2],6),flat_all_graphs=round(100*values[:,:,3].mean(),6),
                           delta_to_16=round(delta.mean(),6),lo=round(lo,6),hi=round(hi,6))


if __name__=="__main__":
    panels=d.load()
    d.CACHE.mkdir(parents=True,exist_ok=True)
    if len(sys.argv)>1:
        i=int(sys.argv[1])
        d.write(d.CACHE/f"late{i}.csv",(r for p in panels[i::2] for r in evaluate(p)))
    else:
        rows=[r for i in range(2) for r in read(d.CACHE/f"late{i}.csv")]
        d.write(d.HERE/"late.csv",aggregate(rows,panels))

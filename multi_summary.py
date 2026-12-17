"""Fixed-K comparisons, paired bootstrap, tie-aware AUC and complete cut curves."""
import csv
import json
import numpy as np
from multi_run import METHODS, DATASETS, OUT

B=10000


def write(name,rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def boot(n):
    return np.random.default_rng(41312).multinomial(n,[1/n]*n,size=B).astype(float)


def calc(x,y,w,den=None,scale=100.):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if den is None:
        den=np.ones(len(x))
    den=np.asarray(den,float)
    assert len(x)==len(y)==len(den)==w.shape[1]
    if not den.sum():
        return dict(numerator=0,ref_numerator=0,denominator=0,value=None,value_lo=None,value_hi=None,
                    reference_value=None,delta=None,lo=None,hi=None,valid_draws=0)
    d=w@den
    ok=d>0
    xx=x-y
    def ci(a):
        return np.quantile(scale*(w@a)[ok]/d[ok],[.025,.975])
    vl,vh=ci(x)
    lo,hi=ci(xx)
    return dict(numerator=x.sum(),ref_numerator=y.sum(),denominator=den.sum(),value=scale*x.sum()/den.sum(),
                value_lo=vl,value_hi=vh,reference_value=scale*y.sum()/den.sum(),
                delta=scale*xx.sum()/den.sum(),lo=lo,hi=hi,valid_draws=int(ok.sum()))


def measures(r,m):
    a=r["metrics"][m]
    b=r["metrics"]["leiden"]
    ids=r["target"]
    gg=[i for i in ids if a["pre"][i]==b["pre"][i]=="C"]
    def cnt(p,ix,phase="post"):
        return sum(p[phase][i]=="C" for i in ix)
    v={
        "loss":(len(gg)-cnt(a,gg),len(gg)-cnt(b,gg),len(gg)),
        "target":(cnt(a,ids),cnt(b,ids),len(ids)),
        "pretarget":(cnt(a,ids,"pre"),cnt(b,ids,"pre"),len(ids)),
        "clean":(a["pre"].count("C"),b["pre"].count("C"),len(a["pre"])),
        "overall":(a["post"].count("C"),b["post"].count("C"),len(a["post"])),
        "passed":(a["passed"],b["passed"],len(r["inserts"])),
        "broken":(a["broken"],b["broken"],len(r["supports"]))}
    if "post_lift" in a:
        v["lift"]=a["post_lift"],b["post_lift"],1
    return v


def summary(d,rows):
    w=boot(len(rows))
    for m in METHODS:
        vals=[measures(r,m) for r in rows]
        for metric in vals[0]:
            a,b,n=zip(*(v[metric] for v in vals))
            yield dict(dataset=d,method=m,metric=metric,units=len(rows),reference="leiden",**calc(a,b,w,n))


def aucs(d,rows):
    for group in ("support","all"):
        rr=[r for r in rows if r["metrics"]["t16"]["auc"][group] is not None]
        if not rr:
            continue
        w=boot(len(rr))
        ref=[r["metrics"]["betweenness"]["auc"][group] for r in rr]
        for m in METHODS[1:]:
            a=[r["metrics"][m]["auc"][group] for r in rr]
            yield dict(dataset=d,method=m,negative=group,units=len(rr),reference="betweenness",
                       **calc(a,ref,w,scale=1))


def tradeoff(r,m,grid):
    # For each attained support cost, choose the last K on the plateau.
    vals={j/len(r["supports"]):i/len(r["inserts"]) for k,i,j in r["metrics"][m]["curve"]}
    x,y=np.asarray(list(vals.items())).T
    assert x[0]==0 and x[-1]==1 and np.all(np.diff(x)>0) and np.all(np.diff(y)<=0)
    return {"linear":np.interp(grid,x,y), "step":y[np.searchsorted(x,grid,side="right")-1]}


def cuts(d,rows):
    if d=="hotpot":
        rows=[r for r in rows if r["support_edges"]]
    grid=np.arange(101)/100
    w=boot(len(rows))
    names=("t1","t4","t8","t16","t24","nonlazy8","flow","betweenness","jaccard","common")
    curves={m:[tradeoff(r,m,grid) for r in rows] for m in names}
    for interpolation in ("linear","step"):
        ref=np.array([v[interpolation] for v in curves["betweenness"]])
        for m in names:
            vals=np.array([v[interpolation] for v in curves[m]])
            avg=100*vals.mean(0)
            for i,y in enumerate(avg):
                extra=dict(value_lo=None,value_hi=None,lo=None,hi=None)
                if i%10==0 or m in ("t16","betweenness"):
                    vv=calc(vals[:,i],ref[:,i],w)
                    extra={k:vv[k] for k in extra}
                yield dict(dataset=d,method=m,interpolation=interpolation,units=len(rows),
                           broken_budget=i,inside=y,delta_vs_betw=y-100*ref[:,i].mean(),**extra)


def hot_common_k(rows):
    for group,sample in [("all",rows),("direct",[r for r in rows if r["support_edges"]])]:
        for m in METHODS[1:]:
            for k in range(1,11):
                a=[]
                for r in sample:
                    c=r["metrics"][m]["curve"]
                    kk=max(k,c[0][0])
                    _,p,b=[point for point in c if point[0]<=kk][-1]
                    a.append((kk,p,b))
                n,p,b=np.mean(a,axis=0)
                yield dict(subset=group,method=m,k=k,graphs=len(a),mean_actual_k=n,inside=100*p,broken=100*b)


def main():
    report,auc,curves,structure=[],[],[],[]
    for name in DATASETS:
        rows=[json.loads(line) for line in (OUT/f"{name}.jsonl").read_text().splitlines()]
        assert len(rows)==(106 if name=="hotpot" else 16)
        report.extend(summary(name,rows))
        auc.extend(aucs(name,rows))
        curves.extend(cuts(name,rows))
        if name=="hotpot":
            write("hotpot_by_k.csv",list(hot_common_k(rows)))
        for r in rows:
            structure.append(dict(dataset=name,seed=r["seed"],k0=r["k0"],k1=r["k1"],cross=r["cross"],
                                  inserted=len(r["inserts"]),support_pairs=len(r["supports"]),
                                  support_edges=r["support_edges"],
                                  **{key+"_"+t:v for t in ("original","edited") for key,v in r[t].items()}))
    write("answers.csv",report)
    write("auc.csv",auc)
    write("curves.csv",curves)
    write("at40.csv",[r for r in curves if r["broken_budget"]==40])
    write("structure.csv",structure)


if __name__=="__main__":
    main()

"""Descriptive diagnostics conditional on observed connections and answer changes.
No fitting, parameter selection or primary hypothesis tests here.
"""
from pathlib import Path
import numpy as np
from paired22 import DATASETS,write,bootstrap
from emit22 import emit
import argparse

def intervals(groups,x):
    _,g=np.unique(groups,return_inverse=True)
    counts=np.bincount(g)
    sums=np.zeros((len(counts),x.shape[1]))
    np.add.at(sums,g,x)
    return np.quantile(bootstrap(sums,counts,20261222,5000),[.025,.975],axis=0)

def study(folder,out,reader=False):
    archive=np.load(folder/"retrieval.npz")
    if reader:
        ans=np.load(folder/"answers.npz")
    null=[]
    partitions=[]
    med=[]
    for d in DATASETS:
        a=np.load(folder/(d+"-alignment.npz"))
        q=archive[d+"_qid"]
        groups=archive[d+"_group"]
        assert np.array_equal(q,a["qids"])
        n=len(q)
        x=a["values"].astype(float)
        assert x.shape==(100,n,3)
        assert not np.any(a["moved"][0])
        assert np.all(x[:,:,1]>=x[:,:,2])
        means=x.mean(1)
        err=x[0]-x[1:].mean(0)
        ci=intervals(groups,err)
        scores=archive[d+"_values"][list(archive["cols"]).index("complete")]
        get=lambda m:scores[list(archive["methods"]).index(m)]
        assert np.array_equal(get("weighted"),x[0,:,0])
        for j,k in enumerate(a["fields"]):
            control=means[1:,j]
            null.append(dict(dataset=d,metric=k,n=n,observed=means[0,j],
                random=control.mean(),minimum=control.min(),maximum=control.max(),
                delta=err[:,j].mean(),group_lo=ci[0,j],group_hi=ci[1,j],
                ge_real=int(sum(control>=means[0,j])),draws=len(control),
                assigned_elsewhere=a["moved"][1:,0].mean(),changed_arcs=a["moved"][1:,1].mean(),
                n_arcs=int(a["num_arcs"]),degree_classes=int(a["classes"])))
        linked=x[0,:,1]==1
        conn=x[0,:,2]==1
        pool=archive[d+"_pool"].astype(float)
        assert np.all(pool>=get("contrastBoost"))
        for k,mask in [("all",np.ones(n,bool)),("no_link",~linked),
                     ("some_not_connected",linked&~conn),("connected",conn)]:
            if not mask.any():continue
            methods=["anchor","weighted","simple","contrastBoost","boostMasked"]
            partitions.append(dict(dataset=d,subset=k,n=int(mask.sum()),pool=pool[mask].mean(),
                **{m:get(m)[mask].mean() for m in methods}))
        if not reader:continue
        assert np.array_equal(ans[d+"_qid"],q) and np.array_equal(ans[d+"_group"],groups)
        for control in ("simple","weighted"):
            names=list(ans["methods"])
            target="contrastBoost"
            m=ans[d+"_values"][:,[names.index(target),names.index(control)],:2]
            for t,c,k in [(1,0,"gain"),(0,1,"loss"),(1,1,"both"),(0,0,"neither")]:
                mask=(get(target)==t)&(get(control)==c)
                if not mask.any():continue
                h=m[mask]
                diff=h[:,0]-h[:,1]
                med.append(dict(dataset=d,control=control,subset=k,n=len(h),
                       target_em=h[:,0,0].mean(),control_em=h[:,1,0].mean(),
                       target_f1=h[:,0,1].mean(),control_f1=h[:,1,1].mean(),
                       extra_em=int(diff[:,0].sum()),f1_change_sum=diff[:,1].sum()))
    out.mkdir(exist_ok=True,parents=True)
    write(out/"alignment.csv",null)
    write(out/"connectivity.csv",partitions)
    if reader:write(out/"response_changes.csv",med)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("tables"))
    p.add_argument("--reader",action="store_true")
    p.add_argument("--emit",action="store_true")
    a=p.parse_args()
    study(Path(__file__).parent/"results22",a.out,a.reader)
    if a.emit:
        for path in sorted(a.out.glob("*.csv")):emit(path)

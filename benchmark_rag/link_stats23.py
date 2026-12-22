"""Descriptive audit of step dependency recovery. No inputs to scoring."""
from pathlib import Path
import numpy as np
from summary23 import write,bootstrap
from emit22 import emit

def summarize(folder,out):
    d=np.load(folder/"study23.npz")
    A,B=[np.load(folder/("links"+p+".npz")) for p in "AB"]
    assert np.array_equal(d["qid"],np.r_[A["qid"],B["qid"]])
    assert np.array_equal(A["columns"],B["columns"]) and np.array_equal(A["names"],B["names"])
    arr=np.concatenate([A["values"],B["values"]],axis=0)
    rows=[];ratios=[]
    for label,mask in (("both",np.ones(len(arr),bool)),("A",np.arange(len(arr))<1411),
                       ("B",np.arange(len(arr))>=1411),("no_title_link",d["flags"][:,0,0]==0),
                       ("hops2",d["hops"]==2),("hops3",d["hops"]==3),("hops4",d["hops"]==4)):
        for policy,v in zip(A["names"],arr[mask].transpose(1,0,2)):
            row=dict(zip(A["columns"],v.sum(0)))
            if policy!="similar":
                for name in A["columns"][14:]:row[name]=""
            rows.append(dict(subset=label,method=policy,**row))
            if label!="both" or policy!="similar":continue
            _,g=np.unique(d["component"][mask],return_inverse=True)
            take=v[:,[6,7,8,9,10,13]].copy()
            take[:,1:4]=take[:,:1]-take[:,1:4]
            totals=np.zeros((len(set(g)),take.shape[1]))
            np.add.at(totals,g,take)
            counts=np.bincount(g,weights=v[:,5])
            ci=np.quantile(bootstrap(totals,counts,20261223,5000),[.025,.975],axis=0)
            for i,k in enumerate(("linked","delta_strongest","delta_cosine","delta_uniform",
                                    "link_possible","linked_without_title_edge")):
                ratios.append(dict(metric=k,num=take[:,i].sum(),den=counts.sum(),
                                   value=take[:,i].sum()/counts.sum(),lo=ci[0,i],hi=ci[1,i]))
    out.mkdir(exist_ok=True,parents=True)
    write(out/"links23.csv",rows)
    write(out/"links_ci23.csv",ratios)

if __name__=="__main__":
    summarize(Path("benchmark_rag/results23"),Path("tables"))
    for name in ("links23.csv","links_ci23.csv"):emit(Path("tables")/name)

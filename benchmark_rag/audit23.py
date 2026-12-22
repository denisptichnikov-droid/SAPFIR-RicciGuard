"""Prespecified slices, stricter overlap audit and a frozen-scoring sensitivity analysis."""
import argparse
from pathlib import Path
import numpy as np
from summary23 import intervals,write,PRIMARY,OLD,sets
from emit22 import emit

def analyze(path,folder,out):
    d=dict(np.load(path))
    data=[]; times=[]
    for j,p in enumerate("AB"):
        z=np.load(folder/("audit"+p+".npz"))
        assert np.array_equal(d["qid"][1411*j:1411*(j+1)],z["qid"])
        data.append(z["values"].astype(float))
        # The second raw field spans both the new index and its searches.
        seconds=z["timing"].copy()
        seconds[1]-=seconds[0]
        times.append(dict(partition=p,old_matched=int(z["same22"]),**dict(zip(
            ("new_index_s","new_search_s","old_index_s","old_search_s"),seconds))))
    audit=dict(zip(z["fields"],np.vstack(data).T))
    def score(method,feature="complete"):
        return d["x"][list(d["metrics"]).index(feature),list(d["names"]).index(method)]
    for key,method in [("old",OLD),("new",PRIMARY)]:
        assert np.array_equal(score(method),audit[key])
        assert np.array_equal(score(method,"pool"),audit[key+"64"])
    masks=list(sets(d))
    g=d["component"]
    order=np.argsort(-np.bincount(g),kind="stable")
    masks.extend([("unseen_all_dev",audit["clean"]==1),("drop_largest",g!=order[0]),
                  ("drop_top10",~np.isin(g,order[:10]))])
    stats=[]
    for tag,mask in masks:
        if not mask.any():continue
        vs=[
           ("end_to_end",audit["new"],audit["old"]),
           ("only_pool_frozen",audit["new"],audit["fixed"]),
           ("rerank_old_pool",audit["fixed"],audit["old"]),
           ("pool_retrained",audit["new"],score("old/set38")),
           ("joint",audit["new"],score("similar/all+")),
           ("joint_marginal",audit["new"],score("similar/marginal")),
           ("pool14_frozen",audit["new14"],audit["fixed14"]),
           ("pool64",audit["new64"],audit["old64"]),
           ("coverage_control",audit["new64"],score("feedback/set38","pool"))]
        dif=np.column_stack([x-y for _,x,y in vs])[mask]
        ci,n,l=intervals(dif,g[mask])
        counts=np.bincount(g[mask])
        for j,(what,x,y) in enumerate(vs):
            stats.append(dict(subset=tag,contrast=what,n=int(mask.sum()),components=n,largest=l,
                   effective=counts.sum()**2/float(counts@counts),target=x[mask].mean(),
                   control=y[mask].mean(),delta=dif[:,j].mean(),group_lo=ci[0,j],group_hi=ci[1,j]))
    out.mkdir(exist_ok=True,parents=True)
    write(out/"audit23.csv",stats)
    write(out/"cost23.csv",times)
    for r in stats:
        if r["subset"]=="both" or r["contrast"]=="end_to_end":print("ADDITIONAL",r)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path,default=Path("results23"))
    p.add_argument("--out",type=Path,default=Path("tables"))
    p.add_argument("--emit",action="store_true")
    args=p.parse_args()
    analyze(args.folder/"study23.npz",args.folder,args.out)
    if args.emit:
        emit(args.out/"audit23.csv")
        emit(args.out/"cost23.csv")

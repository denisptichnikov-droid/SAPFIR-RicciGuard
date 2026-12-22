"""Descriptive answer checks. Outcomes were observed before choosing these slices."""
from pathlib import Path
import numpy as np
from summary23 import PRIMARY, OLD, intervals, write
from emit22 import emit

def diagnostics(root, dest):
    d=dict(np.load(root/"study23.npz"))
    z=dict(np.load(root/"qa23.npz"))
    assert list(z["methods"])==[PRIMARY,OLD] and list(z["fields"])[:2]==["em","f1"]
    assert np.array_equal(d["qid"],z["qid"])
    clean=[]
    for i,part in enumerate("AB"):
        a=dict(np.load(root/("audit"+part+".npz")))
        assert np.array_equal(a["qid"],d["qid"][1411*i:1411*(i+1)])
        clean.extend(a["values"][:,list(a["fields"]).index("clean")])
    ids=[list(d["names"]).index(m) for m in z["methods"]]
    full=d["x"][0,ids].T.astype(bool)
    tokens=d["x"][list(d["metrics"]).index("tokens"),ids].T
    diff=tokens[:,0]-tokens[:,1]
    assert np.array_equal(diff,z["scores"][:,0,3]-z["scores"][:,1,3])
    order=np.argsort(-np.bincount(d["component"]),kind="stable")
    masks={"all":np.ones(len(full),dtype=bool),
           "unseen_all_dev":np.array(clean)==1,
           "drop_top10":~np.isin(d["component"],order[:10]),
           "no_extra_tokens":diff<=0,"within_32":abs(diff)<=32,
           "complete_both":full.all(1),"incomplete_both":~full.any(1),
           "gained":full[:,0]&~full[:,1],"lost":full[:,1]&~full[:,0]}
    stats=[]
    for name,mask in masks.items():
        new=z["scores"][mask,0,:2]
        old=z["scores"][mask,1,:2]
        ci,n,l=intervals(new-old,d["component"][mask])
        for j,key in enumerate(["em","f1"]):
            x=new[:,j]-old[:,j]
            r=dict(subset=name,metric=key,n=len(x),groups=n,largest=l,old=old[:,j].mean(),
                 new=new[:,j].mean(),delta=x.mean(),group_lo=ci[0,j],group_hi=ci[1,j],
                 wins=int(sum(x>0)),losses=int(sum(x<0)),tokens_delta=diff[mask].mean())
            stats.append(r)
    write(dest/"reader_audit23.csv",stats)

if __name__=="__main__":
    diagnostics(Path(__file__).parent/"results23",Path.cwd())
    emit(Path("reader_audit23.csv"))

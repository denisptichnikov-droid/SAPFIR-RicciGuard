"""Post hoc composition sensitivity. Bounds use outcomes and are not estimators."""
from pathlib import Path
import numpy as np
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import coo_matrix
from scipy.stats import binomtest
from emit22 import emit
import hashlib,json,csv,sys
def main():
    loc=Path(__file__).parent/"results27"
    path=loc/"study27.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((loc/"digests.json").read_text())["study27.npz"][1]
    a=np.load(path)
    mask=a["strict"]
    p=a["support"][mask]
    z=dict(zip(a["labels"],a["x"][mask].T))
    diff={"D":z["Y"]-z["Y0"],"M":z["B"]-z["B0"],"J":z["Y"]-z["B"],
          "B_vs_strength":z["B"]-z["strength"],"Y_vs_first":z["Y"]-z["first"],
          "Y_vs_zero":z["Y"]-z["zero"],"Y_vs_strength":z["Y"]-z["strength"]}
    n=len(p)
    assert np.all(p[:,0]!=p[:,1])
    ids,inv,deg=np.unique(p.ravel(),return_inverse=True,return_counts=True)
    A=coo_matrix((np.ones(n*2),(inv,np.repeat(np.arange(n),2))),shape=(len(ids),n)).tocsc()
    weights=1/deg[inv].reshape(-1,2).max(1)
    assert (A@weights<=1+1.e-10).all()
    cap=LinearConstraint(A,0,1)
    def solve(obj,count=None):
        constraints=[cap]
        if count is not None:constraints.append(LinearConstraint(np.ones((1,n)),count,count))
        sol=milp(obj,integrality=1,bounds=Bounds(0,1),constraints=constraints,
              options={"mip_rel_gap":0.0,"time_limit":120.})
        assert sol.success and abs(sol.fun-sol.mip_dual_bound)<1.e-5,(sol.message,sol.fun)
        x=sol.x.round().astype(int)
        assert np.all((x>=0)&(x<=1)) and (A@x<=1).all()
        assert abs(obj@x-sol.fun)<1.e-5
        if count is not None:assert x.sum()==count
        return x
    best=solve(-np.ones(n))
    k=best.sum()
    orig=a["masks"][mask,0]
    print("SIZE",n,len(ids),len(np.unique(np.sort(p,axis=1),axis=0)),int(orig.sum()),int(k),
          int(deg.max()),float(weights.sum()))
    rows=[]
    for label,d in diff.items():
        assert np.isin(d,[-1.,0.,1.]).all()
        lo=solve(d,k)
        hi=solve(-d,k)
        wins=int(sum(d[orig]>0));loss=int(sum(d[orig]<0))
        v=binomtest(wins,wins+loss).pvalue
        row=[label,n,len(ids),k,int(d@lo),int(d@hi),float(d@lo/k),float(d@hi/k),
             format(float(d@weights/weights.sum()),".12f"),wins,loss,v,min(1,7*v)]
        rows.append(row)
        print("RANGE",row)
    out=Path("sensitivity27.csv")
    with out.open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow("contrast n unique_facts max_size min_net max_net min_delta max_delta weighted wins losses p bonferroni7".split())
        w.writerows(rows)
    if "--emit" in sys.argv:emit(out)
    elif (loc/out.name).exists():assert out.read_bytes()==(loc/out.name).read_bytes()
if __name__=="__main__":main()

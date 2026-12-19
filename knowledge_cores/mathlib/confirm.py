"""Confirmation fixed in PROTOCOL3.md."""
import sys, pathlib, json
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from nebula import *
NEW3=["Mathlib."+s for s in "SetTheory.Cardinal RingTheory.Ideal MeasureTheory.Integral CategoryTheory.Bicategory Combinatorics.SimpleGraph Topology.MetricSpace LinearAlgebra.Matrix AlgebraicGeometry.EllipticCurve".split()]
AL=(.5,.85,.95)
def job(s):
    _,A,cyc=section(s); n=len(_); R={}; xs=[]
    for seed in (1,2,3):
        rng=np.random.default_rng(seed); hid=set(rng.choice(len(A),len(A)//10,replace=False).tolist())
        tr=[e for i,e in enumerate(A) if i not in hid]; te=[A[i] for i in sorted(hid)]
        T=adj(n,tr).astype(float); Y=((T+T.T)>0).astype(float); deg=Y.sum(0); use=T.sum(0); lp=np.log1p(use)
        U={(min(e),max(e)):1. for e in tr}; G={l:green(n,U,l) for l in (.1,.3,1.)}
        P=Y/np.maximum(deg,1)[:,None]; Q={a:(1-a)*np.linalg.inv(np.eye(n)-a*P) for a in AL}
        AA=Y@np.diag(1/np.log(np.maximum(deg,2)))@Y
        np_=T.sum(1); idf=np.where(use>0,np.log(max((np_>0).sum(),2)/np.maximum(use,1)),0)
        for x,y in te:
            if deg[x]==0: continue
            S=[x]+np.flatnonzero(T[x]).tolist(); sc={"popularity":use,"adamic_x_pop":AA[x]*lp}
            for l in G: sc[f"nebula_{l}"]=cloud(G[l],S)*lp
            for a in AL: q=Q[a][S].mean(0); sc[f"ppr_{a}"]=q; sc[f"pprpop_{a}"]=q*lp
            sim=(T@(idf**2*T[x]))/np.sqrt(np.maximum(np_,1)); sim[x]=0; sc["knn"]=sim@T
            ok=np.ones(n,bool); ok[S]=False
            for k,v in sc.items():
                v=np.round(v,13); R.setdefault(k,[]).append(1+(v[ok]>v[y]).sum()+((v[ok]==v[y]).sum()-1)/2)
            xs.append(x)
    R={k:1/np.array(v,float) for k,v in R.items()}
    for f in ("ppr","pprpop"): R[f]=R[max((f"{f}_{a}" for a in AL),key=lambda k:R[k].mean())]
    ux,inv=np.unique(xs,return_inverse=True); cnt=np.bincount(inv); idx=np.random.default_rng(9).integers(0,len(ux),(3000,len(ux)))
    def ci(b):
        z0=np.bincount(inv,R["nebula_0.3"]-R[b]); z=z0[idx].sum(1)/cnt[idx].sum(1); return [z0.sum()/cnt.sum(),np.quantile(z,.025),np.quantile(z,.975)]
    return dict(section=s,n=n,tests=len(xs),mrr={k:v.mean() for k,v in R.items()},hit10={k:(v>=.1).mean() for k,v in R.items()},vs={b:ci(b) for b in ("ppr","pprpop","knn","adamic_x_pop","popularity")})
if __name__=="__main__":
    with mp.Pool(3) as p:
        out=[]
        for r in p.imap(job,NEW3): out.append(r); print(json.dumps(r,default=lambda x:round(float(x),4)),flush=True)
    json.dump(out,open(O/"confirm.json","w"),indent=1,default=float)

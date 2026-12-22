"""Fixed-cardinality marginals, projections and exact subset decisions."""
from pathlib import Path
import gzip,json
import numpy as np
from itertools import combinations as comb
from sets23 import T,F,LOOK,ENDS,K
from portable22 import infer

def incidence(A):
    U=np.zeros((len(A),K))
    U[np.arange(len(A))[:,None],A]=1
    return U
U=[incidence(A) for A in T]
B=[(u[:,T[0][:,0]]*u[:,T[0][:,1]]) for u in U]
D1=[np.linalg.pinv(x) for x in U]
D2=[np.linalg.pinv(x) for x in B]
FULL=np.concatenate(U)
HERE=Path(__file__).parent
def trees():
    with gzip.open(HERE/"results23"/"musique23.json.gz","rt") as f:return json.load(f)["joint"]

def read(folder,tag):
    a=[dict(np.load(folder/("bank26_%s_%d.npz"%(tag,j)))) for j in range(1 if tag=="train" else 4)]
    assert len(set(str(t["sha"]) for t in a))==1
    width=max(t["m"].shape[-1] for t in a)
    for t in a:
        t["m"]=np.pad(t["m"],((0,0),(0,0),(0,width-t["m"].shape[-1])))
    return {k:np.concatenate([t[k] for t in a]) for k in a[0] if k!="sha"}

def phi(row,part=T):
    plain=row["p"]
    logits=np.log(plain/(1-plain))
    sem,pair,title,m=[row[k] for k in ("sem","lex","title","m")]
    title=title.astype(int)
    m=m[:,:int(row["nq"])]
    output=[]
    for A in part:
        size=A.shape[1];z=logits[A];p=plain[A]
        base=[np.full(len(A),size),A.max(1),A.sum(1),A.min(1),z.sum(1),z.mean(1),
              z.max(1),z.min(1),p.min(1),p.max(1),p.sum(1),np.full(len(A),m.shape[1]),
              np.full(len(A),plain.sum()),np.full(len(A),(plain>.15).sum())]
        cov=m[A];union=cov.max(1);raw=cov.sum(2)
        uniq=(cov*((cov>0).sum(1)[:,None,:]==1)).sum(2)
        extra=[union.sum(1),raw.sum(1),raw.min(1),raw.max(1),uniq.min(1),uniq.max(1),
               uniq.sum(1),(uniq>0).sum(1)]
        for x in (sem,pair,title,pair+.5*sem+title):
            l,r=np.triu_indices(size,1)
            links=x[A[:,l],A[:,r]]
            by_node=np.stack([links[:,(l==j)|(r==j)].max(1) for j in range(size)],axis=1)
            extra+=[links.mean(1),links.max(1),links.min(1),by_node.min(1)]
        output.append(np.column_stack(base+extra))
    return np.vstack(output).astype(np.float32)

def inputs(a,i):
    return {k:a[k][i] for k in ("p","u","sem","lex","title","m","nq","sizes")}

def weights(model,X):
    v=infer(model,X.reshape(-1,38)).reshape(X.shape[:2])
    w=v/(5.-4.*v)
    return w/w.sum(1,keepdims=True)

def project(w,order):
    """OLS on each slice. The incidence column space includes the intercept."""
    out=[];start=0
    for A,C,P in zip(T,U if order==1 else B,D1 if order==1 else D2):
        a=w[:,start:start+len(A)]
        b=(a@P.T)@C.T if A.shape[1]>order else a
        assert np.max(np.abs((a-b)@C))<1.e-10
        out.append(b)
        start+=len(A)
    return np.concatenate(out,axis=1)

def argmax(v):
    # Keep the original ranking order within the chosen five.
    return np.sort(np.argsort(-v,axis=1,kind="stable")[:,:5],axis=1)

def lengths(sizes):
    return (np.cumsum(sizes[:,F,np.arange(5)],axis=2)<=1024).sum(2)

def score(w,cnt):
    cols=10 if w.shape[1]==91 else 25
    return (w[:,LOOK[:,:cols]]*(ENDS[None,None,:cols]<cnt[:,:,None])).sum(2)

def decide(w,cnt):
    return F[score(w,cnt).argmax(1)]

def exact_results(w,cnt):
    """All outputs are in the same fixed input order and use the same token prefix."""
    s=score(w,cnt)
    orig=s.argmax(1)
    out={"full":F[orig],"first5":np.tile(np.arange(5),(len(w),1)),"degree":argmax(w@FULL)}
    for d in (1,2):
        x=project(w,d)
        t=score(x,cnt)
        out["projection"+str(d)]=F[t.argmax(1)]
        if d==2:
            rho=np.max(np.abs(s-t),axis=1)
            runner=np.partition(t,-2,axis=1)[:,-2]
            cert=(t.max(1)-runner)>2*rho
            assert np.all(t.argmax(1)[cert]==orig[cert])
    v=w[:,:91]
    out["pairs"]=decide(v,cnt)
    out["pair_sum"]=argmax(v@U[0])
    out["pair_max"]=argmax((v[:,:,None]*U[0][None,:,:]).max(1))
    out["pair_plus_triple"]=decide(np.column_stack([w[:,:455],np.zeros((len(w),1001))]),cnt)
    return out,cert

def assess(a,ids):
    n=len(ids)
    assert ids.shape==(n,5) and np.all(np.diff(ids,axis=1)>0)
    r=np.arange(n)[:,None]
    lengths=a["sizes"][r,ids,np.arange(5)]
    mask=(np.cumsum(lengths,axis=1)<=1024)
    hits=np.bitwise_or.reduce(a["gold"][r,ids]*mask,axis=1)
    count=np.asarray([int(v).bit_count() for v in hits])
    return np.stack([count==a["n"],count/a["n"]],axis=1)

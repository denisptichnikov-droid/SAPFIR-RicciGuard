"""No HotpotQA labels in either model fit, including any intermediate estimator."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from conditional22 import collect,fit,predict
from route22 import top,report,record
from windows22 import mask_question
from views22 import select,conditional
from paired22 import write,bootstrap
from base import encoder
from emit22 import emit

def combine(parts):
    out={}
    for k in ("X","E","V"):
        out[k]=np.concatenate([p[k] for p in parts])
    labels=np.concatenate([p["Y"] for p in parts if "Y" in p])
    assert len(labels)==2000 and "Y" not in parts[-1]
    out["Y"]=labels
    rows=[]
    shift=0
    for p in parts:
        q=p["ij"].copy()
        q[:,0]+=shift
        rows.append(q)
        shift+=len(p["X"])
    out["ij"]=np.concatenate(rows)
    return out

def main():
    docs,qs,info,G,sizes,D,Q,rank,ids,A=collect()
    R=encoder().encode([mask_question(G,q["question"]) for q in qs],batch_size=64,
                       normalize_embeddings=True,show_progress_bar=False)
    rd=np.stack([D[js]@r for js,r in zip(ids,R)])
    A["V"]=np.concatenate([A["X"][:,:,:56],rd[:,:,None],(rd-A["X"][:,:,0])[:,:,None]],axis=-1).astype(np.float32)
    parts=[]
    for d in ("2wikimultihopqa","musique"):
        with np.load(f"{d}/regular.npz") as train:
            T={k:train[k] for k in ("X","E","ij","Y")}
            T["V"]=train["V"][:,:,:58]
            parts.append(T)
    B=combine(parts+[A])
    n=len(B["Y"])
    te=np.arange(n,len(B["X"]))
    t=time.perf_counter()
    selections={}
    for name,c in (("node",18),("simple",24),("simpleMasked",24),("context",56),("maskedQuery",58)):
        cols=list(range(c))+([56,57] if name=="simpleMasked" else [])
        train=B["V"][:n][:,:,cols]
        test=B["V"][n:][:,:,cols]
        p=predict(fit(train,B["Y"]),test)
        selections[name]=[top(row) for row in p]
        if name=="maskedQuery":
            edge=conditional(B,np.arange(n),te,False)
            selections["boostMasked"]=select(p,edge)
    print("TRANSFER_FIT_SECONDS",round(time.perf_counter()-t,2))
    names=["boostMasked","simple","simpleMasked","node","maskedQuery","context","weighted","anchor","dense"]
    mat=np.array([[ids[i,selections[m][i]] if m in selections else r[m] for m in names] for i,r in enumerate(rank)])
    from portable22 import Index
    engine=Index(docs,Path(__file__).parent/"results22"/"pooled.json.gz",D=D)
    public=engine.search([q["question"] for q in qs],Q,R)
    print("MATCH_PORTABLE",sum(x==y for x,y in zip(public,mat[:,0].tolist())),len(public))
    print("RANK_HASH",hashlib.sha256(mat.astype("<i4").tobytes()).hexdigest())
    # No relevance information was used during the above indexing and scoring.
    rows=[]
    for i,q in enumerate(qs):
        for j,m in enumerate(names):
            r=record(q,m,mat[i,j],G,sizes,"hotpotqa")
            r["kind"]=q["kind"]
            r["seen_title"]=q["seen_title"]
            rows.append(r)
    report(rows,"hot_rows.csv")
    n=len(qs)
    complete=np.array([r["complete"] for r in rows]).reshape(n,-1)
    recall=np.array([r["recall"] for r in rows]).reshape(n,-1)
    info2=np.array([q["kind"] for q in qs])
    seen=np.array([q["seen_title"] for q in qs])
    groups=np.array([q["group"] for q in qs])
    _,group=np.unique(groups,return_inverse=True)
    delta=complete[:,:1]-complete
    sums=np.zeros((len(set(group)),len(names)))
    np.add.at(sums,group,delta)
    ci=np.quantile(bootstrap(sums,np.bincount(group),20261222,5000),[.025,.975],axis=0)
    out=[]
    for flag,mask in [("all",seen>=0),("no_training_title",seen==0),("bridge",info2=="bridge"),
                      ("comparison",info2=="comparison")]:
        for j,m in enumerate(names):
            out.append(dict(subset=flag,method=m,n=mask.sum(),complete=complete[mask,j].mean(),
                 recall=recall[mask,j].mean(),delta=delta[mask,j].mean(),
                 group_lo=ci[0,j] if flag=="all" else "",group_hi=ci[1,j] if flag=="all" else ""))
    write(Path("transfer.csv"),out)
    np.savez_compressed("transfer.npz",complete=complete,recall=recall,groups=groups,
                        kind=info2,seen=seen,methods=names,qids=[r["qid"] for r in rows[::len(names)]])
    emit(Path("transfer.csv"))
    emit(Path("transfer.npz"))

if __name__=="__main__":
    main()

"""Generate candidate features without passing question annotations into the ranker."""
import argparse
import time
from pathlib import Path
import numpy as np
from route22 import load
from bridge23 import Paths
from conditional22 import windows,link_features
from learn22 import features
from windows22 import mask_question
from base import encoder

def collect(docs,G,D,Q,R,B,idf,questions,policy):
    start=time.perf_counter()
    idx=Paths(docs,G,D)
    W=windows(G,docs)
    cand=[]; xx=[]; zz=[]; pairs=[]; e=[]; old=[]
    for a,q in enumerate(questions):
        d=Q[a]@D.T
        pools,describe,_=idx.search(q,d,B[a],idf)
        ids=pools[policy]
        old.append(pools["old"])
        _,check,x,_=features(G,D,q,d,B[a],idf,candidate_ids=ids if policy!="old" else None)
        assert np.array_equal(check,ids)
        rd=D[ids]@R[a]
        extra=describe(ids)
        for i,j,f in link_features(G,W,ids,q,idf,D,d):
            pairs.append((a,i,j))
            e.append(f)
        cand.append(ids)
        xx.append(x)
        zz.append(np.column_stack([rd,rd-x[:,0],extra]))
        if a%400==0:print("PROGRESS",a,time.perf_counter()-start)
    X=np.stack(xx)
    E=np.array(e,np.float32)
    Z=np.stack(zz).astype(np.float32)
    assert np.isfinite(Z).all() and np.isfinite(E).all()
    print("EXTRACT",policy,len(questions),len(e),time.perf_counter()-start)
    return dict(X=X,Z=Z,E=E,ij=np.asarray(pairs,np.int32),ids=np.array(cand),old=np.array(old))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("policy")
    p.add_argument("--train",action="store_true")
    args=p.parse_args()
    docs,qs,info,G,sizes,D,Q,B,idf=load()
    questions=[q["question"] for q in qs]
    if Path("views/windows.npz").exists():
        view=np.load("views/windows.npz")
        assert str(view["sha"])==info["input_sha256"]
        R=view["R"]
    else:
        R=encoder().encode([mask_question(G,q) for q in questions],batch_size=64,
                            normalize_embeddings=True,show_progress_bar=False)
    A=collect(docs,G,D,Q,R,B,idf,questions,args.policy)
    if args.train:
        assert len(qs)==1000 and not info.get("split") and "source_file" not in info
        A["Y"]=np.array([[int(any(j in g for g in q["support"])) for j in A["ids"][i]]
                        for i,q in enumerate(qs)],dtype=np.uint8)
    np.savez_compressed("features23.npz",policy=args.policy,sha=info["input_sha256"],**A)
    if info.get("split")!="train":
        mask=np.array([all(set(A["ids"][i]).intersection(g) for g in q["support"]) for i,q in enumerate(qs)])
        print("CEILING",args.policy,len(qs),int(mask.sum()),mask.mean())

if __name__=="__main__":
    main()

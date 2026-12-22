"""Evaluate without supplying held-out labels to any fitted stage."""
import os
import time
import hashlib
import json
from pathlib import Path
import numpy as np
from sets23 import train,candidates,T,LOOK,ENDS,optimize,K
from rank23 import order,bank,measures,predict_all
from route22 import top
from base import data,save

def test(policy):
    start=time.perf_counter()
    work=Path.cwd()
    os.chdir(work/"train")
    models=train(policy)
    os.chdir(work/"test")
    a=bank("../train/bank-dev-"+policy+"/features23.npz")
    b=bank("features23.npz")
    assert str(b["policy"])==policy and "Y" not in b
    pred=predict_all(a,b,("base","blind","all"))
    P,U=pred["all"],pred["all+"]
    result={name:order(b["ids"],val) for name,val in pred.items()}
    hypo=np.zeros((sum(map(len,T)),K),dtype=np.float64)
    shift=0
    for A in T:
        for j in range(len(A)):hypo[shift+j,A[j]]=1
        shift+=len(A)
    joint={}
    for i,(x,ids,cost) in enumerate(candidates(b,P,U,False)):
        assert np.array_equal(ids,result["all+"][i,:K])
        independent=np.exp(x[:,4]-x[:,4].max())
        scores={"independent":independent/independent.sum()}
        for n,m in models:
            v=m.predict_proba(x[:,:n])[:,1]
            v=v/(5.-4.*v)
            scores["set"+str(n)]=v/(v.sum()+1.e-12)
        for key,h in scores.items():
            selection=ids[optimize(h,cost)]
            joint.setdefault(key,[]).append(list(selection)+[j for j in result["all+"][i] if j not in selection])
        idx=top(scores["set38"]@hypo,K)
        joint.setdefault("marginal",[]).append(list(ids[idx])+list(result["all+"][i,K:]))
    result.update({k:np.asarray(v) for k,v in joint.items()})
    print("FIT_AND_RERANK_SECONDS",policy,time.perf_counter()-start)
    names=list(result)
    # All rankings frozen before evaluation.
    mat=np.stack(list(result.values()),axis=1).astype("<i4")
    print("RANK23",policy,hashlib.sha256(mat.tobytes()).hexdigest())
    os.chdir("..")
    Path("products").mkdir(exist_ok=True)
    os.chdir("test")
    docs,qs,info=data()
    sizes=np.load("arrays/features.npz")["sizes"]
    assert str(b["sha"])==info["input_sha256"] and info["partition"] in ("A","B")
    assert len(qs)==1411 and sizes.shape==(len(docs),5)
    metrics=[]
    for name,r in result.items():
        assert np.all(np.sort(r,axis=1)==np.sort(b["ids"],axis=1))
        if (policy,name) in [("old","base+"),("similar","set38")]:
            save("old23" if policy=="old" else "new23",r[:,:5],info,{})
        m=measures(qs,sizes,r)
        metrics.append(m)
        print("SCORE23",info["partition"],policy,name,*np.round(100*m.mean(0)[:5],4))
    # Mark direct title links and whether the baseline and selected pool cover each support.
    from route22 import Mentions
    G=Mentions(docs)
    info_rows=[]
    for i,q in enumerate(qs):
        v=[g[0] for g in q["support"]]
        assert len(v)==len(set(v))==q["hops"]
        any_link=any(y in G.edges[x] for x in v for y in v if x!=y)
        gold=set(v)
        missed=gold-set(b["old"][i])
        got=missed&set(b["ids"][i])
        lost=(gold&set(b["old"][i]))-set(b["ids"][i])
        present=set(result["set38"][i,:int(metrics[names.index("set38")][i,5])])
        info_rows.append([int(any_link),len(missed),len(got),len(lost),len(got&present)])
    hid=lambda s:hashlib.sha256(s.encode()).hexdigest()[:16]
    assert len(set(q["id"] for q in qs))==1411
    assert len(set(hid(q["id"]) for q in qs))==1411
    # Short hashes of canonical IDs enable joint clustering across both indexes.
    components=[" ".join(sorted({"p"+hid(docs[g[0]]) for g in q["support"]}|
                 {"a"+hid(v) for v in q["atoms"]})) for q in qs]
    np.savez_compressed("../products/"+info["partition"]+"_"+policy+".npz",
          methods=names,partition=info["partition"],policy=policy,sha=info["input_sha256"],
          qid=[hid(q["id"]) for q in qs],keys=components,group=[q["group"] for q in qs],
          val=np.stack(metrics,axis=1),flags=info_rows,hops=[q["hops"] for q in qs],
          cross=[q["cross"] for q in qs],seen=[int(q["old_corpus_count"]>0) for q in qs])

if __name__=="__main__":
    import sys
    test(sys.argv[1])

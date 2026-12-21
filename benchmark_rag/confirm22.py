"""Train only on the archived development features and score the unseen document lists."""
from pathlib import Path
import numpy as np
import json
import time
from conditional22 import collect
from views22 import augment, evaluate
from learn22 import fit, predict
from route22 import record, report, top
from control22 import controls
from base import save

def join(train,unseen):
    X,Y=train["X"],train["Y"]
    n=len(X)
    assert "Y" not in unseen
    test_index=unseen["ij"].copy()
    test_index[:,0]+=n
    return dict(X=np.concatenate([X,unseen["X"]]),V=np.concatenate([train["V"],unseen["V"]]),
                L=np.concatenate([train["L"],unseen["L"]]),
                Y=Y,ij=np.concatenate([train["ij"],test_index]),
                E=np.concatenate([train["E"],unseen["E"]]))

def main():
    docs,qs,info,G,sizes,D,Q,rank,ids,unseen=collect()
    t0=time.perf_counter()
    augment(unseen,ids,D,Q,info)
    train=dict(np.load("train/regular.npz"))
    n=len(train["X"])
    tr=np.arange(n)
    te=np.arange(n,n+len(qs))
    A=join(train,unseen)
    assert np.max(A["ij"][:,0])<len(A["X"]) and len(A["Y"])==len(tr)
    t=time.perf_counter()
    ordered=evaluate(A,tr,te)
    for i in range(len(qs)):
        rank[i].update({k:ids[i,v[i]] for k,v in ordered.items()})
    print("ORDER_SECONDS",round(time.perf_counter()-t0,3))
    prob={}
    for m,c in (("nodeMasked",18),("simpleMasked",24)):
        cols=list(range(c))+[56,57]
        model=fit(train["V"][:,:,cols],train["Y"])
        prob[m]=predict(model,unseen["V"][:,:,cols])
    for m,c in (("node",18),("simple",24),("edge",37),("path",61)):
        model=fit(train["X"][:,:,:c],train["Y"])
        prob[m]=predict(model,unseen["X"][:,:,:c])
    print("FIT_PREDICT_SECONDS",round(time.perf_counter()-t,2))
    t=time.perf_counter()
    extra=controls(docs,D,Q)
    print("KNN_COMPUTE_SECONDS",round(time.perf_counter()-t,2))
    for i in range(len(qs)):
        rank[i].update({k:v[i] for k,v in extra.items()})
        for name,value in prob.items():
            rank[i][name]=ids[i,top(value[i])]
    # Training/validation window permutation and zero-shot corpus transfer.
    def additional(source,shuffle,prefix):
        order=evaluate(join(source,unseen),tr,te,shuffle)
        for k,r in order.items():
            if k not in ("permuted","permutedBoost","contrastBoost","context","contrast","tree"):continue
            for i in range(len(qs)):
                rank[i][prefix+k]=ids[i,r[i]]
    foreign=dict(np.load("other/regular.npz"))
    assert len(foreign["Y"])==len(train["Y"])==1000
    additional(foreign,False,"foreign_")
    augment(unseen,ids,D,Q,info,shuffle=True)
    shuffled={**train,**dict(np.load("train/shuffled.npz"))}
    additional(shuffled,True,"")
    # Freeze all rankings before touching evidence for this evaluation set.
    root=Path("result")
    root.mkdir(exist_ok=True)
    for name in rank[0]:
        save(name,[r[name] for r in rank],info,dict(n_train=n))
    Path("ranks").rename(root/"ranks")
    # Evaluation only.
    rows=[]
    for i,q in enumerate(qs):
        for m,v in rank[i].items():
            item=record(q,m,v,G,sizes,info["dataset"])
            item["pool_complete"]=int(all(set(g).intersection(ids[i]) for g in q["support"]))
            rows.append(item)
    report(rows,root/("scores22-"+info["dataset"]+".csv"))
    print("POOL_CEILING",round(np.mean([r["pool_complete"] for r in rows])*100,3))

if __name__=="__main__":
    main()

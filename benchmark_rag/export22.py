"""Export fitted trees as data, and verify CPU inference against the originals."""
from pathlib import Path
import argparse
import gzip
import json
import time
import numpy as np
from conditional22 import assemble, model
from learn22 import fit
from portable22 import Index,infer
from base import data
from emit22 import emit

def export(m):
    assert m.classes_.tolist()==[0,1]
    forest=[]
    for group in m._predictors:
        nodes=[]
        for r in group[0].nodes:
            if r["is_leaf"]:
                nodes.append([float(r["value"])])
            else:
                assert not r["is_categorical"]
                nodes.append([int(r["feature_idx"]),float(r["num_threshold"]),int(r["left"]),int(r["right"])])
        forest.append(nodes)
    return dict(intercept=float(m._baseline_prediction.item()),trees=forest)

def train(d):
    pool=["2wikimultihopqa","musique"] if d=="pooled" else [d]
    links=[]; outcomes=[]; V=[]; Y=[]
    for c in pool:
        a=dict(np.load(c+"/regular.npz"))
        q,i,j=a["ij"].T
        use=a["Y"][q,i]>0
        links.append(assemble(a,"local")[use])
        outcomes.append(a["Y"][q[use],j[use]])
        V.append(a["V"][:,:,:58])
        Y.append(a["Y"])
    X=np.concatenate(V)
    links=np.concatenate(links)
    node=fit(X,np.concatenate(Y))
    edge=model().fit(links,np.concatenate(outcomes))
    result=dict(vertex=export(node),link=export(edge))
    out=Path(d+".json.gz")
    out.write_bytes(gzip.compress(json.dumps(result,separators=(",",":")).encode(),mtime=0))
    result=json.loads(gzip.decompress(out.read_bytes()))
    for key,m,x in [("vertex",node,X.reshape(-1,58)),("link",edge,links)]:
        row=x[::3].copy(order="C")
        delta=np.max(np.abs(infer(result[key],row)-m.predict_proba(row)[:,1]))
        print("CHECK",d,key,len(row),delta)
        assert delta<1.e-10
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset")
    a=p.parse_args()
    weights=train(a.dataset)
    if a.dataset!="pooled":
        docs,qs,info=data()
        z=np.load("arrays/features.npz")
        assert str(z["sha"])==info["input_sha256"]
        start=time.perf_counter()
        idx=Index(docs,weights,D=z["D"])
        t=time.perf_counter()
        R=np.load("views/windows.npz")["R"]
        ids=idx.search([q["question"] for q in qs],z["Q"],R)
        end=time.perf_counter()
        ref=json.loads(Path("ref/ranks/boostMasked-0.json").read_text())
        assert ref["data"]==info["input_sha256"] and len(ids)==len(ref["ids"])
        same=sum(x==y for x,y in zip(ids,ref["ids"]))
        print("PORTABLE",a.dataset,same,len(ids),t-start,end-t)
        # Repeated CPU fits on different runners can have small differences.
        assert same>=.98*len(ids)
    emit(weights)

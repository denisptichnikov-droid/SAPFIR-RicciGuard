"""Paired retrieval-only test. Labels enter after all ranked outputs are fixed."""
import hashlib
from pathlib import Path
import numpy as np
from portable22 import Index as Prior
from portable23 import Index
from gate24 import TitleGate
from route22 import tokens
from score import retrieval
from base import data
from summary23 import cluster

def run(tag,j):
    docs,qs,info=data()
    assert info["dataset"]==tag and len(qs)==(1411 if tag=="musique" else 1600)
    sha=info["input_sha256"]
    assert sha==hashlib.sha256(Path("corpus/input.json").read_bytes()).hexdigest()
    if Path("part0.npz").exists():
        blocks=[dict(np.load("part%d.npz"%k)) for k in range(4)]
        assert all(str(b["sha"])==sha for b in blocks)
        assert all(b["first"]==sum(len(c["D"]) for c in blocks[:i]) for i,b in enumerate(blocks))
        D,S=[np.concatenate([b[k] for b in blocks]) for k in ("D","sizes")]
        Q,R=blocks[0]["Q"],blocks[1]["R"]
    else:
        z=np.load("arrays/features.npz")
        v=np.load("windows.npz")
        assert sha==str(z["sha"])==str(v["sha"])
        D,S,Q,R=z["D"],z["sizes"],z["Q"],v["R"]
    assert D.shape==(len(docs),384) and S.shape==(len(docs),5) and R.shape==Q.shape==(len(qs),384)
    sl=slice(j*len(qs)//4,(j+1)*len(qs)//4)
    texts=[r["question"] for r in qs[sl]]
    gate=TitleGate(docs)
    primary=[gate.use_old(q) for q in texts]
    prev=Prior(docs,Path(__file__).parent/"results22"/"musique.json.gz",D=D)
    prior=prev.search(texts,Q[sl],R[sl])
    del prev
    g=np.array([gate.variants(q,old) for q,old in zip(texts,prior)])
    assert np.array_equal(g[:,0],primary)
    strata=[];two=[]
    for q,old in zip(texts,prior):
        hits=gate.matches(q)
        strata.append(hashlib.sha256((tokens(q)[0]+"|"+str(min(len(hits),2))).encode()).hexdigest()[:16])
        two.append(sum(gate.names[v] in hits and len(gate.names[v])>=2 and
                       gate.count[gate.names[v]]==1 for v in old)>=2)
    assert np.all(np.asarray(two)<=g[:,1])
    idx=Index(docs,D=D,sizes=S)
    new=idx.search(texts,Q[sl],R[sl])
    mat=np.array([prior,new],dtype="<i4")
    assert mat.shape==(2,len(texts),5) and np.all((mat>=0)&(mat<len(docs)))
    assert np.all(np.diff(np.sort(mat,axis=2),axis=2)>0)
    h=hashlib.sha256(mat.tobytes()+g.tobytes()).hexdigest()
    print("FROZEN25",tag,j,h,sha,flush=True)
    values=np.zeros((len(texts),2,2))
    for k,q in enumerate(qs[sl]):
        for i,rows in enumerate([prior,new]):
            row=rows[k]
            scores=retrieval(q,row,len(idx.packed(row)))
            values[k,i]=[scores["complete"],scores["recall"]]
    keys=[" ".join(["p"+str(x) for group in q["support"] for x in group]+
                   ["a"+str(x) for x in q.get("atoms",[])]) for q in qs]
    refs=[hashlib.sha256(q["id"].encode()).hexdigest()[:16] for q in qs[sl]]
    np.savez_compressed("confirm_%s_%d.npz"%(tag,j),sha=sha,rank_hash=h,dataset=tag,values=values,
             qid=refs,strata=strata,two=two,component=cluster(keys)[sl],gates=g,docs=len(docs),cross=[q.get("cross",0) for q in qs[sl]])

if __name__=="__main__":
    import sys
    run(sys.argv[1],int(sys.argv[2]))

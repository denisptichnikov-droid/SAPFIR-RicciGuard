"""Frozen exported models. No fitting, changes of threshold, or new features."""
from pathlib import Path
import numpy as np
from summary23 import intervals,write
from emit22 import emit

ROOT=Path(__file__).parent
def compare(path,out):
    obj=dict(np.load(path))
    x=obj["outcomes"]
    assert x.shape==(1600,3,2) and len(set(obj["qid"]))==1600
    assert np.isfinite(x).all() and np.all((x>=0)&(x<=1)) and np.all(x[:,:,0]<=x[:,:,1])
    rows=[]
    for i,control in enumerate(obj["models"][1:],1):
        diff=x[:,0]-x[:,i]
        ci,n,l=intervals(diff,obj["component"])
        for j,k in enumerate(("complete","recall")):
            v=diff[:,j]
            r=dict(dataset=str(obj["dataset"]),metric=k,n=len(v),groups=n,largest=l,
                   control=control,prior=x[:,i,j].mean(),new=x[:,0,j].mean(),delta=v.mean(),
                   group_lo=ci[0,j],group_hi=ci[1,j],wins=int(sum(v>0)),losses=int(sum(v<0)))
            rows.append(r)
            print("EXTERNAL23",r)
    write(out/("external_"+str(obj["dataset"])+".csv"),rows)

def run():
    from base import data
    from portable22 import Index as Prior
    from portable23 import Index
    from score import retrieval
    import hashlib
    docs,qs,info=data()
    tag=info["dataset"]
    assert len(qs)==1600 and tag in ("hotpotqa","2wikimultihopqa")
    sha=info["input_sha256"]
    assert sha==hashlib.sha256(Path("corpus/input.json").read_bytes()).hexdigest()
    if Path("part0.npz").exists():
        blocks=[dict(np.load("part%d.npz"%j)) for j in range(8)]
        assert tag=="hotpotqa" and all(str(b["sha"])==sha for b in blocks)
        assert all(b["first"]==sum(len(c["D"]) for c in blocks[:i]) for i,b in enumerate(blocks))
        D,S=[np.concatenate([b[k] for b in blocks]) for k in ("D","sizes")]
        Q,R=blocks[0]["Q"],blocks[1]["R"]
    else:
        z=np.load(next(Path(".").rglob("features.npz")))
        v=np.load(next(Path(".").rglob("windows.npz")))
        assert sha==str(z["sha"])==str(v["sha"])
        D,S,Q,R=z["D"],z["sizes"],z["Q"],v["R"]
    assert D.shape==(len(docs),384) and S.shape==(len(docs),5) and R.shape==Q.shape==(1600,384)
    texts=[r["question"] for r in qs]
    models=["musique23","musique","pooled" if tag=="hotpotqa" else "2wikimultihopqa"]
    idx=Index(docs,D=D,sizes=S)
    ranks=[idx.search(texts,Q,R)]
    print("New model done")
    for name in models[1:]:
        prev=Prior(docs,ROOT/"results22"/(name+".json.gz"),D=D)
        ranks.append(prev.search(texts,Q,R))
        print("Control done",name)
        del prev
    mat=np.array(ranks,dtype="<i4")
    assert mat.shape==(3,1600,5) and np.all((mat>=0)&(mat<len(docs)))
    assert np.all(np.diff(np.sort(mat,axis=2),axis=2)>0)
    h=hashlib.sha256(mat.tobytes()).hexdigest()
    print("FROZEN23",tag,h,sha)
    values=np.zeros((len(qs),3,2))
    for j,q in enumerate(qs):
        for i,rows in enumerate(ranks):
            row=rows[j]
            scores=retrieval(q,row,len(idx.packed(row)))
            values[j,i]=[scores["complete"],scores["recall"]]
    path=Path("external_"+tag+".npz")
    np.savez_compressed(path,sha=sha,rank_hash=h,dataset=tag,models=models,outcomes=values,
        component=np.unique([q["group"] for q in qs],return_inverse=True)[1],
        qid=[hashlib.sha256(q["id"].encode()).hexdigest()[:16] for q in qs])
    compare(path,Path.cwd())
    emit(path)
    emit(path.with_suffix(".csv"))

if __name__=="__main__":
    run()

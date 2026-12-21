"""Verify QA against independent retrieval and recompute paired EM and answer F1."""
from pathlib import Path
import numpy as np
from paired22 import DATASETS,read as read_retrieval,bootstrap,write
from summarize import read_scores
from emit22 import emit
import argparse

METHODS=["contrastBoost","simple","weighted"]
FIELDS=["em","f1","completion_tokens","prompt_tokens"]
def pack(folder,ranking,out):
    evidence={}
    for _,r in read_retrieval(ranking):
        if r["method"] not in METHODS: continue
        key=(r["dataset"],r["qid"],r["method"])
        assert key not in evidence
        evidence[key]=r
    pred={}
    for _,r in read_scores(folder):
        key=(r["dataset"],r["qid"],r["method"])
        assert key in evidence and key not in pred
        a=evidence[key]
        for k in ("complete","recall","complete5","recall5","mrr"):
            assert abs(float(a[k])-float(r[k]))<1.e-10
        assert int(a["tokens"])==int(r["context_tokens"])<=1024
        assert int(a["used"])==int(r["used"])-int(r["truncated"])
        assert int(r["used"])<=5 and 0<=int(r["completion_tokens"])<=32
        assert 0<=float(r["f1"])<=1 and int(r["em"]) in (0,1)
        pred[key]=[float(r[k]) for k in FIELDS]
    assert set(pred)==set(evidence) and len(pred)==3011*3
    arrays=dict(methods=METHODS,fields=FIELDS)
    for d in DATASETS:
        ids=sorted({q for ds,q,m in pred if ds==d})
        arrays[d+"_qid"]=np.asarray(ids)
        arrays[d+"_group"]=np.asarray([evidence[d,i,METHODS[0]]["group"] for i in ids])
        arrays[d+"_values"]=np.array([[pred[d,q,m] for m in METHODS] for q in ids])
    np.savez_compressed(out,**arrays)
    print("VERIFIED_QA",len(pred))

def compute(path,out):
    z=np.load(path)
    assert list(z["methods"])==METHODS
    out.mkdir(exist_ok=True,parents=True)
    stats=[]
    deltas=[]
    results=[]
    draws=[]
    grouped=[]
    for i,d in enumerate(DATASETS):
        x=z[d+"_values"]
        n=len(x)
        assert n in (1411,1600)
        results.append(x.mean(0))
        diff=(x[:,:1,:2]-x[:,1:,:2]).reshape(n,-1)
        draws.append(bootstrap(diff,np.ones(n),20261222+2*i,5000))
        _,g=np.unique(z[d+"_group"],return_inverse=True)
        counts=np.bincount(g)
        sums=np.zeros((len(counts),diff.shape[1]))
        np.add.at(sums,g,diff)
        grouped.append(bootstrap(sums,counts.astype(float),20261223+2*i,5000))
    results.append(np.mean(results,axis=0))
    draws.append(np.mean(draws,axis=0))
    grouped.append(np.mean(grouped,axis=0))
    for k,d in enumerate((*DATASETS,"macro")):
        v=results[k]
        ci=np.quantile(draws[k],[.025,.975],axis=0)
        gi=np.quantile(grouped[k],[.025,.975],axis=0)
        for j,m in enumerate(METHODS):
            stats.append(dict(dataset=d,method=m,**dict(zip(FIELDS,v[j]))))
            if j==0:continue
            for h,f in enumerate(FIELDS[:2]):
                a=2*(j-1)+h
                deltas.append(dict(dataset=d,target=METHODS[0],control=m,metric=f,
                                   delta=v[0,h]-v[j,h],lo=ci[0,a],hi=ci[1,a],
                                   group_lo=gi[0,a],group_hi=gi[1,a]))
    write(out/"answers.csv",stats)
    write(out/"answer_contrasts.csv",deltas)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path)
    p.add_argument("--ranking",type=Path)
    p.add_argument("--out",type=Path,default=Path("tables"))
    p.add_argument("--path",type=Path,default=Path("answers.npz"))
    p.add_argument("--emit",action="store_true")
    a=p.parse_args()
    if a.folder: pack(a.folder,a.ranking,a.path)
    compute(a.path,a.out)
    if a.emit:
        emit(a.path)
        for file in sorted(a.out.glob("*.csv")):emit(file)

"""Third cycle. Verify split identity and estimate paired conditional effects with random-mixture controls."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from paired22 import write
from emit22 import emit

ROOT=Path(__file__).parent/"results24"
TAGS=["musique","2wikimultihopqa","hotpotqa"]
def pack(src,path):
    arrays={}
    for tag in TAGS:
        blocks=[dict(np.load(src/("gate_%s_%d.npz"%(tag,j)))) for j in range(4)]
        assert all(str(t["dataset"])==tag and t["sha"]==blocks[0]["sha"] for t in blocks)
        for k in ("values","qid","component","gates","cross"):
            arrays[tag+"_"+k]=np.concatenate([t[k] for t in blocks])
        arrays[tag+"_sha"]=blocks[0]["sha"]
        arrays[tag+"_rank_hash"]=[str(t["rank_hash"]) for t in blocks]
        arrays[tag+"_docs"]=blocks[0]["docs"]
    np.savez_compressed(path,**arrays)

def estimate(tbl,grp,seed):
    _,g=np.unique(grp,return_inverse=True)
    sizes=np.bincount(g)
    sums=np.zeros((len(sizes),tbl.shape[1]))
    np.add.at(sums,g,tbl)
    rng=np.random.default_rng(seed)
    out=[]
    for _ in range(50):
        i=rng.integers(len(sizes),size=(100,len(sizes)))
        out.append(sums[i].sum(1)/sizes[i].sum(1)[:,None])
    return np.vstack([tbl.mean(0),*out]),len(sizes),int(max(sizes))

def report(path,dest):
    data=dict(np.load(path))
    meta=json.loads((ROOT/"pools.json").read_text())
    rows=[];tests=[];allsets=[]
    for k,tag in enumerate(TAGS):
        m=next(x for x in meta if x["dataset"]==tag)
        def get(f):return data[tag+"_"+f]
        assert int(get("docs"))==m["corpus"] and str(get("sha"))==m["input_sha256"]
        n=m["queries"]
        assert len(get("qid"))==len(set(get("qid")))==n
        x=get("values")
        assert x.shape==(n,2,2) and (x[:,:,0]<=x[:,:,1]).all() and (x>=0).all() and (x<=1).all()
        assert np.isin(x[:,:,0],[0,1]).all()
        g=get("gates")
        assert g.shape==(n,3) and np.isin(g,[0,1]).all()
        assert (g[:,1]<=g[:,2]).all() and (g[:,2]<=g[:,0]).all()
        methods=["old","new","title","chain","in_five"]
        outcomes=np.column_stack([x[:,0,0],x[:,1,0],np.where(g,x[:,0,0,None],x[:,1,0,None])])
        recall=np.column_stack([x[:,0,1],x[:,1,1],np.where(g,x[:,0,1,None],x[:,1,1,None])])
        rates=np.column_stack([np.ones(n),np.zeros(n),g])
        masks=[(tag,np.ones(n,bool))]
        if tag=="musique":masks.append(("no_AB_overlap",get("cross")==0))
        for sub,mask in masks:
            tbl=np.column_stack([outcomes,rates])
            boot,groups,largest=estimate(tbl[mask],get("component")[mask],20262401+k)
            scores=boot[:,:5]
            mixture=boot[:,5:]*scores[:,0,None]+(1-boot[:,5:])*scores[:,1,None]
            diffs=scores-mixture
            if tag==sub:allsets.append((scores,diffs))
            for j,name in enumerate(methods):
                old=outcomes[mask,0];new=outcomes[mask,1];test=outcomes[mask,j]
                rows.append(dict(subset=sub,method=name,n=len(test),groups=groups,largest=largest,
                    old_rate=boot[0,j+5],complete=test.mean(),recall=recall[mask,j].mean(),
                    expected_random=mixture[0,j],win_old=int((test>old).sum()),loss_old=int((test<old).sum()),
                    win_new=int((test>new).sum()),loss_new=int((test<new).sum())))
            contrasts(sub,methods,scores,diffs,tests)
    means=np.mean([t[0] for t in allsets],axis=0)
    diffs=np.mean([t[1] for t in allsets],axis=0)
    contrasts("macro",methods,means,diffs,tests)
    write(dest/"gate24.csv",rows)
    write(dest/"contrasts24.csv",tests)
    for r in tests:
        if r["method"]=="title" and r["control"] in ("old","random"):
            print("TEST24",r)

def contrasts(tag,methods,scores,diffs,out):
    for j,m in enumerate(methods):
        if j==0:continue
        for base in (["old"] if j==1 else ["old","new","random"]):
            d=diffs[:,j] if base=="random" else scores[:,j]-scores[:,methods.index(base)]
            lo,hi=np.quantile(d[1:],[.025,.975])
            out.append(dict(subset=tag,method=m,control=base,complete=scores[0,j],delta=d[0],lo=lo,hi=hi))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path)
    p.add_argument("--emit",action="store_true")
    args=p.parse_args()
    if args.folder:
        here=Path.cwd()
        path=here/"study24.npz"
        pack(args.folder,path)
        report(path,here)
        if args.emit:
            for f in (path,here/"gate24.csv",here/"contrasts24.csv"):emit(f)
    else:
        import tempfile
        for name,(size,h) in json.loads((ROOT/"digests.json").read_text()).items():
            b=(ROOT/name).read_bytes()
            assert len(b)==size and hashlib.sha256(b).hexdigest()==h,name
        with tempfile.TemporaryDirectory() as t:
            out=Path(t)
            report(ROOT/"study24.npz",out)
            for name in ("gate24.csv","contrasts24.csv"):
                assert (ROOT/name).read_bytes()==(out/name).read_bytes()
                print("EXACT",name)

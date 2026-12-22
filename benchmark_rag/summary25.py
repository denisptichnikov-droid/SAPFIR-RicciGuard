"""Fourth cycle. Verify split identity and estimate paired conditional effects with random-mixture controls."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from paired22 import write
from emit22 import emit

ROOT=Path(__file__).parent/"results25"
TAGS=["musique","2wikimultihopqa","hotpotqa"]
def pack(src,path):
    arrays={}
    for tag in TAGS:
        blocks=[dict(np.load(src/("confirm_%s_%d.npz"%(tag,j)))) for j in range(4)]
        assert all(str(t["dataset"])==tag and t["sha"]==blocks[0]["sha"] for t in blocks)
        for k in ("values","qid","component","gates","cross","strata","two"):
            arrays[tag+"_"+k]=np.concatenate([t[k] for t in blocks])
        arrays[tag+"_sha"]=blocks[0]["sha"]
        arrays[tag+"_rank_hash"]=[str(t["rank_hash"]) for t in blocks]
        arrays[tag+"_docs"]=blocks[0]["docs"]
    np.savez_compressed(path,**arrays)

def stratified_expected(counts,z,g,y0,y1):
    """Mean over all assignments of the observed decisions within each stratum."""
    weight=np.bincount(z,weights=counts)
    choose=np.bincount(z,weights=counts*g)
    p=choose/np.maximum(weight,1.)
    return (counts@y1+p@np.bincount(z,weights=counts*(y0-y1)))/counts.sum()

def resample(y0,y1,g,two,group,stratum,seed):
    _,idx=np.unique(group,return_inverse=True)
    _,z=np.unique(stratum,return_inverse=True)
    rng=np.random.default_rng(seed)
    n=idx.max()+1
    y=np.where(g,y0,y1)
    simpler=np.where(two,y0,y1)
    mat=np.column_stack([y0,y1,y,g,simpler])
    data=[]
    for rep in range(5001):
        m=np.ones(len(g)) if rep==0 else np.bincount(rng.integers(n,size=n),minlength=n)[idx]
        a,b,v,p,d=m@mat/m.sum()
        w=stratified_expected(m,z,g,y0,y1)
        data.append([a,b,v,v-a,v-b,v-(p*a+(1-p)*b),v-w,v-d])
    return np.array(data)

def report(path,dest):
    data=dict(np.load(path))
    meta=json.loads((ROOT/"pools.json").read_text())
    rows=[];tests=[];allsets=[]
    prior=dict(np.load(ROOT.parent/"results24"/"study24.npz"))
    def contrasts(tag,boot):
        for j,key in enumerate(["old","new","random","stratified","two_names"],3):
            lo,hi=np.quantile(boot[1:,j],[.025,.975])
            tests.append(dict(subset=tag,control=key,control_complete=boot[0,2]-boot[0,j],
                 chain=boot[0,2],delta=boot[0,j],lo=lo,hi=hi))
    for k,tag in enumerate(TAGS):
        m=next(x for x in meta if x["dataset"]==tag)
        def get(f):return data[tag+"_"+f]
        assert int(get("docs"))==m["corpus"] and str(get("sha"))==m["input_sha256"]
        n=m["queries"]
        assert len(get("qid"))==len(set(get("qid")))==n
        assert not set(get("qid")).intersection(prior[tag+"_qid"])
        if tag=="musique":
            ab=np.load(ROOT.parent/"results23"/"study23.npz")
            assert not set(get("qid")).intersection(ab["qid"])
        x=get("values")
        assert x.shape==(n,2,2) and (x[:,:,0]<=x[:,:,1]).all() and (x>=0).all() and (x<=1).all()
        assert np.isin(x[:,:,0],[0,1]).all()
        g=get("gates")[:,1]
        two=get("two")
        assert two.shape==g.shape==(n,) and (two<=g).all()
        masks=[(tag,np.ones(n,bool))]
        if tag=="musique":masks.append(("no_ABC_overlap",get("cross")==0))
        for sub,mask in masks:
            a,b=x[mask,0,0],x[mask,1,0]
            dec=g[mask]
            groups=get("component")[mask]
            strata=get("strata")[mask]
            v=np.where(dec,a,b)
            r=np.where(dec,x[mask,0,1],x[mask,1,1])
            boot=resample(a,b,dec,two[mask],groups,strata,20262501+k)
            assert np.allclose(boot[0,:3],[a.mean(),b.mean(),v.mean()])
            if tag==sub:allsets.append(boot)
            mixed=sum(len(set(dec[strata==z]))>1 for z in np.unique(strata))
            rows.append(dict(subset=sub,n=len(v),components=len(set(groups)),largest=int(max(np.bincount(groups))),
                titles_only=int(sum(two[mask])),select_old=int(sum(dec)),strata=len(set(strata)),mixed=mixed,
                old=a.mean(),new=b.mean(),chain=v.mean(),old_recall=x[mask,0,1].mean(),new_recall=x[mask,1,1].mean(),
                chain_recall=r.mean(),win_old=int((v>a).sum()),loss_old=int((v<a).sum()),
                win_new=int((v>b).sum()),loss_new=int((v<b).sum())))
            contrasts(sub,boot)
    contrasts("macro",np.mean(allsets,axis=0))
    write(dest/"gate25.csv",rows)
    write(dest/"contrasts25.csv",tests)
    for r in tests:
        if r["subset"]=="macro" or r["control"]=="old":
            print("TEST25",r)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path)
    p.add_argument("--emit",action="store_true")
    args=p.parse_args()
    if args.folder:
        here=Path.cwd()
        path=here/"study25.npz"
        pack(args.folder,path)
        report(path,here)
        if args.emit:
            for f in (path,here/"gate25.csv",here/"contrasts25.csv"):emit(f)
    else:
        import tempfile
        for name,(size,h) in json.loads((ROOT/"digests.json").read_text()).items():
            b=(ROOT/name).read_bytes()
            assert len(b)==size and hashlib.sha256(b).hexdigest()==h,name
        with tempfile.TemporaryDirectory() as t:
            out=Path(t)
            report(ROOT/"study25.npz",out)
            for name in ("gate25.csv","contrasts25.csv"):
                assert (ROOT/name).read_bytes()==(out/name).read_bytes()
                print("EXACT",name)

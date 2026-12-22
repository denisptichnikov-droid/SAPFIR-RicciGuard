"""Audit matched question-level scores, reconstruct nine outcome series and run paired bootstrap."""
from pathlib import Path
import argparse
import json
import numpy as np
from paired22 import write,bootstrap
from emit22 import emit

POLICIES=["similar","old","feedback","semantic","words","bridge"]
METRICS=["complete","recall","complete5","in16","pool","used","tokens"]
PRIMARY="similar/set38"
OLD="old/base+"
# The stored depth diagnostic is always 16 (the optimizer itself considers 14).

def cluster(keys):
    parent=list(range(len(keys)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    seen={}
    for i,words in enumerate(keys):
        for k in words.split():
            x,y=find(i),find(seen.setdefault(k,i))
            parent[max(x,y)]=min(x,y)
    return np.unique([find(i) for i in range(len(keys))],return_inverse=True)[1]

def pack(folder,dest):
    manifest=json.loads((Path(__file__).parent/"results23/pools.json").read_text())
    objs=[]
    allkeys=[]
    for part in "AB":
        data={}
        values=[]
        flags=[]
        names=[]
        for policy in POLICIES:
            files=list(folder.rglob(part+"_"+policy+".npz"))
            assert len(files)==1
            with np.load(files[0]) as z:
                assert str(z["partition"])==part and str(z["policy"])==policy
                assert str(z["sha"])==next(a["input_sha256"] for a in manifest if a["partition"]==part)
                for k in ("qid","keys","hops","cross","seen","group"):
                    assert np.array_equal(data.setdefault(k,z[k]),z[k])
                assert len(z["qid"])==1411 and len(set(z["qid"]))==1411
                x=z["val"]
                assert x.shape==(1411,10,7)
                assert np.isfinite(x).all()
                assert np.all((x[:,:,:5]>=0)&(x[:,:,:5]<=1))
                assert np.all((x[:,:,5]<=5)&(x[:,:,6]<=1024)&(x[:,:,6]>0))
                assert np.all(x[:,:,0]<=x[:,:,2]) and np.all(x[:,:,2]<=x[:,:,3])
                assert np.all(x[:,:,3]<=x[:,:,4]) and np.all(x[:,:,4]==x[:,:1,4])
                assert np.all(x[:,:,0]<=x[:,:,1])
                names.extend(policy+"/"+str(m) for m in z["methods"])
                values.append(x)
                flags.append(z["flags"])
        assert len(set(names))==60
        if objs:assert names==objs[0]["names"]
        f=np.stack(flags,axis=1)
        assert np.all(f[:,:,:2]==f[:,:1,:2])
        assert np.all(f[:,:,4]<=f[:,:,2]) and np.all(f[:,:,2]<=f[:,:,1])
        data["names"]=names
        data["x"]=np.concatenate(values,axis=1)
        data["flags"]=f.astype(np.uint8)
        allkeys.extend(data.pop("keys"))
        objs.append(data)
    packed={k:np.concatenate([obj[k] for obj in objs]) for k in objs[0] if k!="names"}
    packed["x"]=packed["x"].transpose(2,1,0).copy()
    packed["component"]=cluster(allkeys)
    packed["support"]=cluster([" ".join(k for k in words.split() if k[0]=="p") for words in allkeys])
    assert len(set(packed["qid"]))==2822
    np.savez_compressed(dest,names=names,metrics=METRICS,policies=POLICIES,**packed)

def intervals(delta,g):
    _,index=np.unique(g,return_inverse=True)
    sizes=np.bincount(index)
    sums=np.zeros((len(sizes),delta.shape[1]))
    np.add.at(sums,index,delta)
    ci=np.quantile(bootstrap(sums,sizes,20261223,5000),[.025,.975],axis=0)
    return ci,len(sizes),max(sizes)

def sets(d):
    whole=np.ones(len(d["qid"]),bool)
    yield "both",whole
    yield "A",np.arange(len(whole))<1411
    yield "B",np.arange(len(whole))>=1411
    yield "no_cross",d["cross"]==0
    yield "unseen_corpus",d["seen"]==0
    yield "no_title_link",d["flags"][:,0,0]==0
    yield "has_title_link",d["flags"][:,0,0]>0
    yield "missing_old",d["flags"][:,0,1]>0
    yield "all_in_old",d["flags"][:,0,1]==0
    for h in (2,3,4):yield "hops"+str(h),d["hops"]==h

def summary(path,out):
    d=dict(np.load(path))
    x=d["x"].transpose(2,1,0)
    names=list(d["names"])
    assert x.shape==(2822,len(names),7)
    assert list(d["metrics"])==METRICS and list(d["policies"])==POLICIES
    assert len(set(d["qid"]))==2822
    stats=[]; paired=[]; missed=[]
    for label,mask in sets(d):
        v=x[mask]
        n=len(v)
        if not n:continue
        means=v.mean(0)
        for j,m in enumerate(names):
            stats.append(dict(subset=label,method=m,n=n,**dict(zip(METRICS,means[j]))))
        for j,p in enumerate(POLICIES):
            f=d["flags"][mask,j,1:].sum(0)
            missed.append(dict(subset=label,policy=p,n=n,**dict(zip(("absent","restored","displaced","kept_after_set38"),f))))
        if label not in ("both","A","B"):continue
        ordered=[(m,0) for m in names if m!=PRIMARY]+[(p+"/set38",4) for p in POLICIES[1:]]
        ordered.extend([(OLD,1),("similar/all+",1)])
        target=v[:,names.index(PRIMARY)]
        diff=np.column_stack([target[:,i]-v[:,names.index(m),i] for m,i in ordered])
        ci,ng,largest=intervals(diff,d["component"][mask])
        qi=intervals(diff,np.arange(n))[0]
        si=intervals(diff,d["support"][mask])[0]
        for j,(m,k) in enumerate(ordered):
            z=diff[:,j]
            paired.append(dict(subset=label,control=m,metric=METRICS[k],n=n,components=ng,largest=largest,
                delta=z.mean(),group_lo=ci[0,j],group_hi=ci[1,j],question_lo=qi[0,j],
                question_hi=qi[1,j],support_lo=si[0,j],support_hi=si[1,j],
                wins=int(sum(z>0)),losses=int(sum(z<0)),ties=int(sum(z==0))))
    out.mkdir(exist_ok=True,parents=True)
    write(out/"metrics23.csv",stats)
    write(out/"paired23.csv",paired)
    write(out/"coverage23.csv",missed)
    for r in paired:
        if (r["metric"],r["control"]) in [("complete",OLD),("complete","similar/all+"),("pool","old/set38")]:
            print("REGISTERED",r["subset"],r["metric"],r["control"],r["delta"],r["group_lo"],r["group_hi"],r["wins"],r["losses"],r["components"],r["largest"])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path)
    p.add_argument("--path",type=Path,default=Path("study23.npz"))
    p.add_argument("--out",type=Path,default=Path("tables"))
    p.add_argument("--emit",action="store_true")
    args=p.parse_args()
    if args.folder:pack(args.folder,args.path)
    summary(args.path,args.out)
    if args.emit:
        emit(args.path)
        for f in sorted(args.out.glob("*23.csv")):emit(f)

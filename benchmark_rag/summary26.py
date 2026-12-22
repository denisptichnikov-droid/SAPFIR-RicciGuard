"""Recreate paired tables from anonymous question-level observations. No text or networks required."""
from pathlib import Path
import numpy as np
import hashlib,json,sys,tempfile
from paired22 import write,bootstrap
from emit22 import emit
ROOT=Path(__file__).parent
STORE=ROOT/"results26"
TAGS=["musique","2wikimultihopqa","hotpotqa","qasc","news","frames"]
MAIN="shared_clique"
def pack(folder,dest):
    d={}
    for tag in TAGS:
        z=dict(np.load(folder/("measures26_"+tag+".npz")))
        assert str(z.pop("tag"))==tag
        for k,v in z.items():
            d[tag+"_"+k]=v
    np.savez_compressed(dest,**d)

def analyze(path,out):
    d=dict(np.load(path))
    meta=json.loads((STORE/"pools.json").read_text())
    rows=[];ci=[];info=[];subset=[];core=[];allpoints=[]
    prior24=np.load(ROOT/"results24"/"study24.npz")
    prior25=np.load(ROOT/"results25"/"study25.npz")
    def tests(tag,names,mean,draws,n,y=None):
        target=names.index(MAIN)
        contrasts=[(target,j) for j in range(len(names)) if j!=target]
        contrasts+=[(names.index(k),names.index(t)) for k,t in [
           ("projection1","full"),("projection2","full"),("degree","full"),
           ("pairs","full"),("co0","exact0"),("graph_clique","shared_clique"),
           ("first5","full"),("shared_mass","cos_clique")]]
        for k,j in contrasts:
            diff=mean[k,0]-mean[j,0]
            lo,hi=np.quantile(draws[:,k]-draws[:,j],[.025,.975]) if draws is not None else ("","")
            win=loss=""
            if y is not None and names[j]!="swap":
                win=int(sum(y[:,k,0]>y[:,j,0]));loss=int(sum(y[:,k,0]<y[:,j,0]))
            ci.append(dict(tag=tag,method=names[k],control=names[j],n=n,
                    delta=diff,lo=lo,hi=hi,wins=win,losses=loss,recall_delta=mean[k,1]-mean[j,1]))
    for i,tag in enumerate(TAGS):
        a={k[len(tag)+1:]:v for k,v in d.items() if k.startswith(tag+"_")}
        m=next(r for r in meta if r["dataset"]==tag)
        n=m["queries"]
        assert len(a["qid"])==len(set(a["qid"]))==n
        if tag in TAGS[:3]:
            for old in (prior24,prior25):
                assert not set(old[tag+"_qid"]).intersection(a["qid"])
            if tag=="musique":
                assert not set(np.load(ROOT/"results23"/"study23.npz")["qid"]).intersection(a["qid"])
        names=list(a["names"])
        if i==0:allnames=names
        assert names==allnames and len(names)==len(set(names))
        y=a["y"];assert y.shape==(n,len(names),2)
        assert np.isfinite(y).all() and (y>=0).all() and (y<=1).all()
        assert np.all(y[:,:,0]<=y[:,:,1]+1.e-12)
        _,g=np.unique(a["component"],return_inverse=True)
        sizes=np.bincount(g)
        eff=n**2/float(sizes@sizes)
        sums=np.zeros((len(sizes),len(names)))
        np.add.at(sums,g,y[:,:,0])
        ok=eff>=30 and sizes.max()<.25*n
        draws=bootstrap(sums,sizes,20262601+i,5000) if ok else None
        if i<3:
            assert ok
            core.append(draws)
        mean=y.mean(0)
        allpoints.append(mean)
        for j,k in enumerate(names):
            rows.append(dict(tag=tag,method=k,n=n,complete=mean[j,0],recall=mean[j,1]))
        tests(tag,names,mean,draws,n,y)
        t=np.median(a["timing"],axis=1)*1000/n
        info.append(dict(tag=tag,n=n,docs=m["corpus"],groups=len(sizes),largest=max(sizes),effective=eff,
             allow_ci=int(ok),full_ms=t[0],pair_ms=t[1],speedup=t[0]/t[1],ceiling=a["possible"].mean(),
             cert=a["cert"].mean(),same_full=a["same"].mean(),same_mass=a["agreement"].mean(),
             changed_share=a["change"].mean(),same_additive=a["ad_agree"].mean(),
             nonbinding=a["no_clip"].mean(),agreement_nonbinding=a["ad_agree"][a["no_clip"]].mean() if a["no_clip"].any() else ""))
        masks=[("two",a["n"]==2),("three",a["n"]==3),("four",a["n"]==4),("three_plus",a["n"]>=3),
            ("two_to_five",a["n"]<=5),("possible",a["possible"]),("no_clip",a["no_clip"])]
        if tag=="musique":masks.append(("no_shared_ABCD",a["cross"]==0))
        for sub,sel in masks:
            if not np.any(sel):continue
            row=dict(tag=tag,subset=sub,n=int(sel.sum()))
            for method in (MAIN,"full","exact_two","co0","exact0","chain","old","first5","cos_clique",
                              "local_clique","shared_mass","additive","lex_strength","swap","projection1","projection2"):
                row[method]=y[sel,names.index(method),0].mean()
            subset.append(row)
    for tag,keep in (("core",slice(0,3)),("outside",slice(3,6)),("six",slice(None))):
        mean=np.mean(allpoints[keep],axis=0)
        for j,k in enumerate(names):
            rows.append(dict(tag=tag,method=k,n="",complete=mean[j,0],recall=mean[j,1]))
        tests(tag,names,mean,np.mean(core,axis=0) if tag=="core" else None,"")
    for filename,table in [("metrics26",rows),("paired26",ci),("audit26",info),("slices26",subset)]:
        write(out/(filename+".csv"),table)
    for r in ci:
        if r["tag"]=="core" and r["method"]==MAIN:
            print("CORE26",r["control"],r["delta"],r["lo"],r["hi"])

if __name__=="__main__":
    if len(sys.argv)>1:
        folder=Path(sys.argv[1])
        path=Path("study26.npz")
        pack(folder,path)
        analyze(path,Path.cwd())
        for f in [path,folder/"pair26.json.gz",*sorted(Path.cwd().glob("*26.csv"))]:emit(f)
    else:
        for name,(size,h) in json.loads((STORE/"digests.json").read_text()).items():
            b=(STORE/name).read_bytes()
            assert len(b)==size and hashlib.sha256(b).hexdigest()==h,name
        with tempfile.TemporaryDirectory() as t:
            out=Path(t)
            analyze(STORE/"study26.npz",out)
            for name in ("metrics26.csv","paired26.csv","slices26.csv","audit26.csv"):
                assert (STORE/name).read_bytes()==(out/name).read_bytes()
                print("EXACT",name)

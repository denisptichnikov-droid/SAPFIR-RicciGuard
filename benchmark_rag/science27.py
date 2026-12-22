"""Factorial graph test on previously unscored QASC questions."""
from study26 import swap,clique,fit_extensions,extra,train,pairdata
from order26 import *
from paired22 import write,bootstrap
from summary23 import cluster
from emit22 import emit
import sys,tempfile,hashlib
STORE=HERE/"results27"

def load_all(folder):
    blocks=[dict(np.load(folder/("bank27_%02d.npz"%j))) for j in range(12)]
    width=max(t["m"].shape[-1] for t in blocks)
    for t in blocks:t["m"]=np.pad(t["m"],((0,0),(0,0),(0,width-t["m"].shape[-1])))
    return {k:np.concatenate([t[k] for t in blocks]) for k in blocks[0]}

def add(w):
    x=(w@D1[0].T)@U[0].T
    assert np.allclose(x@U[0],w@U[0],atol=1.e-10,rtol=0.)
    return x

def generate(folder,out):
    a=load_all(folder)
    assert a["sizes"].max()*5<=1024 and not a["title"].any()
    ref=np.load(HERE/"results26"/"study26.npz")
    assert not set(ref["qasc_qid"]).intersection(a["qid"])
    assert len(set(a["qid"]))==len(a["qid"])
    b=read(folder,"train")
    st,_e,_a,_d=fit_extensions(b)
    params=json.loads(gzip.decompress((HERE/"results26"/"pair26.json.gz").read_bytes()))
    cols=params["columns"]
    X=pairdata(a)
    L=a["lex"][:,T[0][:,0],T[0][:,1]].astype(float)
    assert np.array_equal(X[:,:,26:30],np.repeat(L[:,:,None].astype(np.float32),4,axis=2))
    def eval_weights(l):
        x=X[:,:,cols].copy()
        x[:,:,26:30]=l[:,:,None]
        return infer(params["model"],x.reshape(-1,len(cols))).reshape(len(x),91)
    def B(w):
        # Resolve all objective ties in the same order as the published rule.
        return clique(add(w),a)
    scores={}
    W=eval_weights(L)
    L0=add(L)
    V=eval_weights(L0)
    scores["Y"]=clique(W,a)
    scores["Y0"]=clique(V,a)
    scores["B"]=B(W)
    scores["B0"]=B(V)
    scores["zero"]=clique(eval_weights(0*L),a)
    scores["first"]=np.tile(np.arange(5),(len(L),1))
    Z=extra(a,X)
    scores["strength"]=clique(st.predict_proba(Z.reshape(-1,Z.shape[-1]))[:,1].reshape(len(L),91),a)
    for k,w in (("B",W),("B0",V)):
        d=w@U[0]
        assert np.allclose(np.take_along_axis(d,scores[k],axis=1).sum(1),
                           np.sort(d,axis=1)[:,-5:].sum(1),atol=1.e-10,rtol=0)
    def transfer(x,y):return np.abs(y-x).sum(1)/np.maximum(2*x.sum(1),1.e-12)
    lchange=[];wchange=[]
    for j in range(8):
        r=swap(L,20262710+j,768)
        u=swap(W,20262730+j,768)
        lchange.append(transfer(L,r));wchange.append(transfer(W,u))
        scores["raw%d"%j]=clique(eval_weights(r),a)
        scores["post%d"%j]=clique(u,a)
    print("LOCKED27",hashlib.sha256(np.stack(list(scores.values())).astype("<i4").tobytes()).hexdigest())
    vals={k:assess(a,row)[:,0] for k,row in scores.items()}
    for key in ("raw","post"):vals[key]=np.mean([vals.pop(key+str(j)) for j in range(8)],axis=0)
    np.savez_compressed(out,qid=a["qid"],masks=a["masks"],strict=a["strict"],support=a["supports"],
            labels=list(vals),x=np.column_stack(list(vals.values())),neg=(L0< -1.e-9).mean(1),
            high=(L0>1+1.e-9).mean(1),raw_change=np.mean(lchange,axis=0),post_change=np.mean(wchange,axis=0))

def summarize(path,out):
    a=dict(np.load(path))
    n=len(a["qid"])
    z=dict(zip(a["labels"],a["x"].T))
    assert np.all(a["masks"]<=a["strict"][:,None])
    v={"D":z["Y"]-z["Y0"],"M":z["B"]-z["B0"],"J":z["Y"]-z["B"],
       "interaction":z["Y"]-z["Y0"]-z["B"]+z["B0"],
       "B_vs_strength":z["B"]-z["strength"],"Y_vs_strength":z["Y"]-z["strength"],
       "Y_vs_first":z["Y"]-z["first"],"Y_vs_zero":z["Y"]-z["zero"],
       "Y_vs_rawswap":z["Y"]-z["raw"],"Y_vs_postswap":z["Y"]-z["post"]}
    D=np.column_stack(list(v.values()))
    rows=[];ci=[];orders=[]
    def comp(mask):return cluster([" ".join(map(str,pair)) for pair in a["support"][mask]])
    strict=a["strict"];orig=a["masks"][:,0]
    g=comp(strict)
    top=np.argsort(-np.bincount(g),kind="stable")
    masks={"match":orig,"strict":strict,"all":np.ones(n,bool)}
    for j in (1,5,10):
        m=strict.copy()
        m[strict]=~np.isin(g,top[:j])
        masks["drop"+str(j)]=m
    for i,mask in enumerate(a["masks"].T):
        assert len(np.unique(a["support"][mask]))==2*mask.sum()
        orders.append(dict(order=i,n=int(mask.sum()),**dict(zip(v,D[mask].mean(0)))))
    for index,(name,m) in enumerate(masks.items()):
        g=comp(m);c=np.bincount(g)
        eff=c.sum()**2/float(c@c)
        rows.append(dict(subset=name,n=int(sum(m)),groups=len(c),largest=max(c),effective=eff,
             **{k:y[m].mean() for k,y in z.items()},
             **{k:a[k][m].mean() for k in ("neg","high","raw_change","post_change")}))
        y=D[m]
        dif=y.mean(0)
        if max(c)<len(y)*.25 and eff>=30:
            sums=np.zeros((len(c),y.shape[1]))
            np.add.at(sums,g,y)
            l,h=np.quantile(bootstrap(sums,c,20262701+index,10000),[.025,.975],axis=0)
        else:l=h=[""]*len(v)
        for j,k in enumerate(v):
            ci.append(dict(subset=name,contrast=k,delta=dif[j],lo=l[j],hi=h[j],
                 positive=int(sum(y[:,j]>0)),negative=int(sum(y[:,j]<0))))
    for f,r in [("science27",rows),("paired27",ci),("orders27",orders)]:
        write(out/(f+".csv"),r)
    for x in ci[:len(v)]:print("MATCH27",x)

if __name__=="__main__":
    if len(sys.argv)>1:
        path=Path("study27.npz")
        generate(Path(sys.argv[1]),path)
        summarize(path,Path.cwd())
        emit(path)
        for f in sorted(Path.cwd().glob("*27.csv")):emit(f)
    else:
        for name,(size,h) in json.loads((STORE/"digests.json").read_text()).items():
            b=(STORE/name).read_bytes()
            assert len(b)==size and hashlib.sha256(b).hexdigest()==h,name
        with tempfile.TemporaryDirectory() as t:
            out=Path(t)
            summarize(STORE/"study27.npz",out)
            for name in ("science27.csv","paired27.csv","orders27.csv"):
                assert (STORE/name).read_bytes()==(out/name).read_bytes()
                print("EXACT",name)

"""Evaluate predeclared graph treatments. Only the training bank fits parameters."""
import sys
import hashlib
from time import perf_counter
from sklearn.ensemble import HistGradientBoostingClassifier
from order26 import *
from pilot26 import train,pairdata
from export22 import export
from emit22 import emit

def swap(w,seed,nsteps=512):
    """Positive symmetric weights on all 91 edges. Random weight-exchange moves on four vertices."""
    rng=np.random.default_rng(seed)
    y=w.copy()
    J=np.zeros((K,K),int)
    J[T[0][:,0],T[0][:,1]]=np.arange(91)
    J+=J.T
    for _ in range(nsteps):
        a,b,c,d=rng.choice(K,4,replace=False)
        r,s,t,u=J[a,b],J[c,d],J[a,c],J[b,d]
        left=np.minimum(y[:,r],y[:,s])
        right=np.minimum(y[:,t],y[:,u])
        move=rng.random(len(y))*(left+right)-right
        y[:,r]-=move;y[:,s]-=move;y[:,t]+=move;y[:,u]+=move
    assert y.min()>=-1.e-12 and np.allclose(y@U[0],w@U[0],rtol=0,atol=1.e-11)
    return y

def extra(a,X):
    # Raw lexical strength of both endpoints. No self-loops.
    st=a["lex"][:,T[0][:,0],T[0][:,1]]@U[0]
    return np.concatenate([X[:,:,:26],st[:,T[0]],X[:,:,38:]],axis=2).astype(np.float32)

def fit_extensions(a):
    X=pairdata(a)
    label=a["gold"][:,T[0]]
    y=((label>0).all(2)&(label[:,:,0]!=label[:,:,1]))
    exact=y&(a["n"][:,None]==2)
    ref=np.concatenate([X[:,:,:30],X[:,:,38:]],axis=-1)
    model=lambda:HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=8,l2_regularization=1.5,
            learning_rate=.10,min_samples_leaf=55,early_stopping=False,random_state=20261223)
    Z=extra(a,X)
    print("FIT",X.shape,int(y.sum()),int(exact.sum()))
    return (model().fit(Z.reshape(-1,Z.shape[-1]),y.ravel()),
            model().fit(ref.reshape(-1,ref.shape[-1]),exact.ravel()),
            model().fit(X[:,:,:30].reshape(-1,30),y.ravel()),
            model().fit(X[:,:,:30].reshape(-1,30),exact.ravel()))

def clique(w,a):
    return np.vstack([decide(w[j:j+32],lengths(a["sizes"][j:j+32])) for j in range(0,len(w),32)])

def direct(model,a,cols):
    X=pairdata(a)[:,:,cols]
    w=infer(model,X.reshape(-1,len(cols))).reshape(len(X),91)
    return clique(w,a),w

def full(a,model,diagnose):
    out=[]
    caps=[]
    for j in range(0,len(a["p"]),32):
        sl=slice(j,min(j+32,len(a["p"])))
        X=np.array([phi(inputs(a,i)) for i in range(sl.start,sl.stop)])
        w=weights(model,X)
        cnt=lengths(a["sizes"][sl])
        if diagnose:
            res,c=exact_results(w,cnt)
            out.append(res);caps.extend(c)
        else:out.append({"full":decide(w,cnt)})
    return {k:np.vstack([x[k] for x in out]) for k in out[0]},np.asarray(caps)

def timings(a,oldmodel,newmodel,cols):
    # Same pure-numeric evaluator, CPU, in blocks of 32. Fixed common shortlist excluded.
    n=len(a["p"]);times=np.zeros((2,3))
    def block(b,r):
        if r==0:return full(b,oldmodel,False)[0]["full"]
        return direct(newmodel,b,cols)[0]
    def portion(i,j):
        return {k:a[k][i:j] for k in ("sizes","p","u","sem","lex","title","m","nq")}
    for r in range(2):block(portion(0,8),r)
    output=[[],[]]
    for j in range(0,n,32):
        b=portion(j,j+32)
        for t in range(3):
            for r in ([(j//32+t)%2,1-(j//32+t)%2]):
                start=perf_counter()
                ids=block(b,r)
                times[r,t]+=perf_counter()-start
                if t==0:output[r].append(ids)
                else:assert np.array_equal(output[r][-1],ids)
    return times,[np.vstack(x) for x in output]

def main(folder,tag):
    a=read(folder,tag)
    training=read(folder,"train")
    assert len(set(training["qid"])&set(a["qid"]))==0
    models=train(folder)
    st,exact,co0,exact0=fit_extensions(training)
    oldmodel=trees()
    cols,clf=models["shared"];model=export(clf)
    if tag=="musique":
        path=Path("pair26.json.gz")
        path.write_bytes(gzip.compress(json.dumps(dict(columns=cols,model=model),separators=(",",":")).encode(),mtime=0))
        print("WEIGHT_DIGEST",hashlib.sha256(path.read_bytes()).hexdigest())
    out,cert=full(a,oldmodel,True)
    X=pairdata(a)
    for k,(features,m) in models.items():
        w=m.predict_proba(X[:,:,features].reshape(-1,len(features)))[:,1].reshape(len(X),91)
        out[k+"_clique"]=clique(w,a)
        if k=="shared":pair=w
    Z=extra(a,X)
    out["lex_strength"]=clique(st.predict_proba(Z.reshape(-1,Z.shape[-1]))[:,1].reshape(len(X),91),a)
    out["exact_two"]=clique(exact.predict_proba(X[:,:,cols].reshape(-1,len(cols)))[:,1].reshape(len(X),91),a)
    for k,m in (("co0",co0),("exact0",exact0)):
        out[k]=clique(m.predict_proba(X[:,:,:30].reshape(-1,30))[:,1].reshape(len(X),91),a)
    out["shared_mass"]=argmax(pair@U[0])
    proj=(pair@D1[0].T)@U[0].T
    assert np.allclose(pair@U[0],proj@U[0],rtol=0,atol=1.e-10)
    out["additive"]=clique(proj,a)
    out["shared_max"]=argmax((pair[:,:,None]*U[0][None,:,:]).max(1))
    # Independent vertex probability for a separate diagnostic.
    out["vertex"]=argmax(a["p"])
    timed,decisions=timings(a,oldmodel,model,cols)
    for actual,k in zip(decisions,["full","shared_clique"]):
        assert np.array_equal(actual,out[k])
    print("TIMINGS",tag,timed.tolist())
    # Compare one-vertex projection and marginal ranking also at a non-binding budget.
    no_clip=np.max(a["sizes"],axis=1).sum(1)<=1024
    agree=np.all(out["additive"]==out["shared_mass"],axis=1)
    stg=pair@U[0]
    S=stg.sum(1)
    closed=(stg[:,T[0]].sum(2)-S[:,None]/(K-1))/(K-2)
    assert np.allclose(proj,closed,atol=1.e-11,rtol=0.)
    assert np.allclose(np.take_along_axis(stg,out["additive"],1)[no_clip].sum(1),
                       np.take_along_axis(stg,out["shared_mass"],1)[no_clip].sum(1),atol=1.e-9,rtol=0.)
    change=[]
    for j in range(12):
        y=swap(pair,20261227+j)
        out["swap%d"%j]=clique(y,a)
        change.append(np.abs(y-pair).sum(1)/(2*pair.sum(1)))
    h=hashlib.sha256(np.stack(list(out.values())).astype("<i4").tobytes()).hexdigest()
    print("FIXED",tag,h)
    val={k:assess(a,row) for k,row in out.items()}
    val["swap"]=np.mean([val.pop("swap%d"%j) for j in range(12)],axis=0)
    for j,k in enumerate(("old","dense","bm25")):val[k]=a["other"][:,j]
    val["chain"]=np.where(a["keep"][:,None],val["old"],val["full"])
    y=np.stack(list(val.values()),axis=1)
    assert np.isfinite(y).all() and (y>=0).all() and (y<=1).all()
    n=len(y)
    possible=(np.bitwise_or.reduce(a["gold"],axis=1)==(1<<a["n"])-1)
    assert (y[:,0,0]<=possible).all() and (val["shared_clique"][:,0]<=possible).all()
    print("CHECK26",tag,n,"ceiling",possible.mean(),"cert",cert.mean())
    for k in val:print("POINT26",tag,k,*np.round(100*val[k].mean(0),5))
    np.savez_compressed("measures26_"+tag+".npz",tag=tag,names=list(val),y=y,qid=a["qid"],n=a["n"],
            no_clip=no_clip,ad_agree=agree,component=a["component"],cross=a["cross"],timing=timed,rankhash=h,cert=cert,
            change=np.mean(change,axis=0),possible=possible,
            same=np.all(out["full"]==out["shared_clique"],axis=1),
            agreement=np.all(out["shared_mass"]==out["shared_clique"],axis=1))

if __name__=="__main__":main(Path("bank"),sys.argv[1])

"""Cycle 4. Contextual geometry, conditional scoring, and a dependency forest."""
import numpy as np
from conditional22 import collect, K, SEED, fit, predict, model, assemble, KFold
from route22 import record, report, top
from tree22 import choose
import time

def augment(A,ids,D,Q,info,shuffle=False):
    z=np.load("views/windows.npz")
    assert str(z["sha"])==info["input_sha256"]
    q,i,j=A["ij"].T
    n=len(ids)
    W,R=z["W"],z["R"]
    assert R.shape==Q.shape
    direct={tuple(pair):k for pair,k in zip(z["ij"],z["index"])}
    if shuffle:
        # Relabel windows within the same source article. Held candidates,
        # graph, degrees and aggregate article-level distribution do not change.
        rng=np.random.default_rng(SEED)
        grouped={}
        for pair in direct: grouped.setdefault(pair[0],[]).append(pair)
        moved=0
        for keys in grouped.values():
            values=[direct[k] for k in keys]
            rng.shuffle(values)
            for k,v in zip(keys,values):
                moved+=int(direct[k]!=v)
                direct[k]=v
        print("WINDOW_PERMUTATION",moved,len(direct))
    lookup=np.array([direct[u,v] if (u,v) in direct else direct[v,u]
                     for u,v in zip(ids[q,i],ids[q,j])])
    x=A["X"]
    # Compute in bounded batches to avoid an edge-by-corpus matrix.
    def dot(d,e):
        return np.concatenate([np.einsum("ij,ij->i",d[a:a+4096],e[a:a+4096])
                 for a in range(0,len(d),4096)])
    def cosine(emb):
        return np.concatenate([dot(emb[q[a:a+4096]],W[lookup[a:a+4096]]) for a in range(0,len(q),4096)])
    raw,masked=cosine(Q),cosine(R)
    rd=np.stack([D[js]@r for js,r in zip(ids,R)])
    row=q*K+i
    col=q*K+j
    def best(ix,score):
        out=np.full(n*K,-np.inf)
        np.maximum.at(out,ix,score)
        out[~np.isfinite(out)]=0
        return out
    def contrast(v):
        count=np.bincount(row,minlength=n*K)[row]
        total=np.bincount(row,weights=v,minlength=n*K)[row]
        diff=(v*count-total)/(count+2)
        return diff,v-best(row,v)[row]
    base=x[q,i,7]
    top_parent=base*A["E"][:,0]
    primary=(top_parent==best(col,top_parent)[col])
    def reduce(v):
        return [best(col,v),best(col,v*base),best(col,np.where(primary,v,-np.inf))]
    unmasked=reduce(raw)
    target=reduce(masked)+reduce(masked-raw)
    c,e=contrast(raw)
    h,f=contrast(masked)
    relative=reduce(c)+reduce(h)+reduce(e)+reduce(f)
    add=np.column_stack(unmasked+target+relative).reshape(n,K,-1)
    A["V"]=np.concatenate([x[:,:,:56],rd[:,:,None],(rd-x[:,:,0])[:,:,None],add],axis=-1).astype(np.float32)
    A["L"]=np.column_stack([raw,masked,c,e,h,f]).astype(np.float32)

def conditional(A,tr,te,view=True):
    q,i,j=A["ij"].T
    trq=np.flatnonzero(np.isin(q,tr))
    sel=trq[A["Y"][q[trq],i[trq]]>0]
    val=np.flatnonzero(np.isin(q,te))
    data=assemble(A,"local")
    if view:data=np.column_stack([data,A["L"]])
    estimator=model().fit(data[sel],A["Y"][q[sel],j[sel]])
    scores=estimator.predict_proba(data[val])[:,1]
    lut=np.zeros(len(A["X"]),int)
    lut[te]=np.arange(len(te))
    return lut[q[val]],i[val],j[val],scores

def select(p,edges,forest=False):
    r,s,t,a=edges
    out=[]
    for k in range(len(p)):
        sel=np.flatnonzero(r==k)
        src,dst,pr=s[sel],t[sel],a[sel]
        if forest:
            out.append(choose(p[k],src,dst,pr))
            continue
        positive=np.zeros(K)
        arrival=np.zeros(K)
        adj=np.zeros((K,K))
        joint=p[k,src]*pr
        adj[src,dst]=joint
        np.add.at(arrival,dst,joint)
        np.maximum.at(positive,dst,p[k,src]*np.maximum(0,pr-p[k,dst]))
        second=np.zeros(K)
        np.maximum.at(second,dst,pr*np.clip(arrival[src]-adj[dst,src],0,1))
        out.append(top(p[k]+.55*positive+.15*second))
    return np.array(out)

def evaluate(A,tr,te,shuffled=False):
    X=A["V"]
    out={}
    scores={}
    for m,c in ([("permuted",X.shape[2])] if shuffled else
                  [("context",56),("maskedQuery",58),("rawWindow",61),("window",67),("contrast",X.shape[2])]):
        p=predict(fit(X[tr,:,:c],A["Y"][tr]),X[te,:,:c])
        scores[m]=p
        out[m]=np.array([top(v) for v in p])
    edges=conditional(A,tr,te)
    if shuffled:
        out["permutedBoost"]=select(scores["permuted"],edges)
    else:
        p=scores["contrast"]
        out["contrastBoost"]=select(p,edges)
        out["tree"]=select(p,edges,True)
        noembed=conditional(A,tr,te,False)
        out["boostlocal"]=select(scores["context"],noembed)
        out["boostMasked"]=select(scores["maskedQuery"],noembed)
        cols=list(range(24))+[56,57]
        lightweight=predict(fit(X[tr][:,:,cols],A["Y"][tr]),X[te][:,:,cols])
        out["simpleMasked"]=np.array([top(v) for v in lightweight])
    return out

if __name__=="__main__":
    docs,qs,info,G,sizes,D,Q,rank,ids,A=collect()
    A["Y"]=np.array([[int(any(j in g for g in q["support"])) for j in ids[i]]
                for i,q in enumerate(qs)],dtype=np.uint8)
    t=time.perf_counter()
    rows=[]
    for perm in [False,True]:
        augment(A,ids,D,Q,info,shuffle=perm)
        suffix="shuffled" if perm else "regular"
        np.savez_compressed(suffix+".npz",**({k:A[k] for k in ("V","L")} if perm else A))
        for tr,va in KFold(n_splits=3,shuffle=True,random_state=SEED).split(ids):
            res=evaluate(A,tr,va,perm)
            for m,r in res.items():
                for n,a in enumerate(va):
                    rows.append(record(qs[a],m,ids[a,r[n]],G,sizes,info["dataset"]))
    print("CROSS_FIT_SECONDS",round(time.perf_counter()-t,2))
    report(rows)

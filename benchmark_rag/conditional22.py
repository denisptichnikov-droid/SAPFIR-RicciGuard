"""Conditional link scoring and cross-fitted aggregation.

No document strings, identifiers, answer tokens, or labels become model features.
"""
from collections import defaultdict
import re
import time
import numpy as np
from sklearn.model_selection import KFold
from sklearn.ensemble import HistGradientBoostingClassifier
from learn22 import K,SEED,features,fit,predict
from route22 import words, tokens, load, record, report, top

def stem(w):
    # Coarse matching of shared prefixes such as "directed" and "director".
    return w[:5] if len(w)>=6 else w

def windows(G,docs):
    out={}
    for i,doc in enumerate(docs):
        for h,sent in enumerate(re.split(r"(?<=[.!?])\s+",doc.split("\n",1)[1])):
            s=tokens(sent)
            for j,_,a in G.match(s):
                if i==j: continue
                left=s[max(0,a-10):a][::-1]
                from windows22 import span
                end=a+span(s,a,G.title[j])
                right=s[end:end+10]
                out.setdefault((i,j),[]).append(([stem(t) for t in left],[stem(t) for t in right]))
    return out

def local(G,W,u,v,terms):
    w,fw,num,pos,st=G.edges[u][v]
    rem=terms.keys()-{stem(t) for t in G.title[u]+G.title[v]}
    z=sum(terms[t] for t in rem)+1.e-6
    cw=rem & {stem(t) for t in st}
    ctx=W.get((u,v) if fw else (v,u),[])
    near={}
    left=right=0.
    for pair in ctx:
        for side,seq in enumerate(pair):
            amt=0.
            for k,t in enumerate(seq):
                if t not in rem: continue
                x=terms[t]/(1.+k/4)
                near[t]=max(near.get(t,0.),x)
                if seq.index(t)==k:amt+=x
            if side==0:left=max(left,amt/z)
            else:right=max(right,amt/z)
    return [w,fw,num,pos,len(ctx),len(cw),sum(terms[t] for t in cw)/z,
            len(near),sum(near.values())/z,left,right]

def link_features(G,W,ids,q,idf,D,d):
    lookup={u:i for i,u in enumerate(ids)}
    terms={stem(w):float(idf.get(w,0.)) for w in sorted(set(words(q)))}
    # Use a fixed sorted iteration for exact repeatability across hash seeds.
    pairs=[]
    for i,u in enumerate(ids):
        row=[]
        for v in G.edges[u]:
            if v not in lookup: continue
            j=lookup[v]
            sim=float(D[u]@D[v])
            rho=(d[v]-d[u]*sim)/np.sqrt(max(1.e-5,(1-d[u]**2)*(1-sim**2)))
            f=local(G,W,u,v,terms)
            uniq=G.body[v]-G.body[u]
            new=sum(terms[x] for x in terms.keys() & {stem(t) for t in uniq})/(sum(terms.values())+1.e-6)
            row.append((i,j,f+[sim,rho,new]))
        if not row:continue
        m=sum(x[2][8] for x in row)
        a=max(x[2][8] for x in row)
        for i,j,f in row:
            pairs.append((i,j,f+[len(row),f[8]/(.02+m),f[8]-a]))
    return pairs

def collect():
    docs,qs,info,G,sizes,D,Q,B,idf=load()
    t=time.perf_counter()
    W=windows(G,docs)
    rank,ids,X,ij,vals=[],[],[],[],[]
    for n,q in enumerate(qs):
        d=Q[n]@D.T
        simple,candidates,x,cuts=features(G,D,q["question"],d,B[n],idf)
        for i,j,f in link_features(G,W,candidates,q["question"],idf,D,d):
            ij.append((n,i,j))
            vals.append(f)
        rank.append(simple)
        ids.append(candidates)
        X.append(x)
    X=np.asarray(X,dtype=np.float32)
    print("PAIR_FEATURES",X.shape,len(ij),"seconds",round(time.perf_counter()-t,3))
    return (docs,qs,info,G,sizes,D,Q,rank,np.array(ids),
            dict(X=X,ij=np.asarray(ij,dtype=np.int32),E=np.array(vals,dtype=np.float32)))

def model():
    return HistGradientBoostingClassifier(learning_rate=.1,max_iter=75,max_leaf_nodes=9,
                          min_samples_leaf=22,l2_regularization=1.5,early_stopping=False,random_state=SEED)

def assemble(A,mode):
    X=A["X"]
    q,i,j=A["ij"].T
    # Matched capacity conditional controls. The flat branch omits local edge attributes.
    nodecols=[0,2,3,6,7,8,9,10,11,12,13,14,18,19,21,23,24,25,30,31,37,38]
    val=np.column_stack([X[q,i][:,nodecols],X[q,j][:,nodecols]])
    if mode=="flat":return val
    return np.column_stack([val,A["E"]])

def messages(A,train,test,mode,base_prob):
    q,i,j=A["ij"].T
    sel=np.isin(q,train)
    good=np.flatnonzero(sel)
    idx=good[A["Y"][q[good],i[good]]>0]
    target=A["Y"][q[idx],j[idx]]
    va=np.flatnonzero(np.isin(q,test))
    data=assemble(A,mode)
    scores=model().fit(data[idx],target).predict_proba(data[va])[:,1]
    lut=np.full(len(A["X"]),-1)
    lut[test]=np.arange(len(test))
    r,s,t=lut[q[va]],i[va],j[va]
    p=base_prob
    def aggregate(x):
        mx=np.zeros_like(p)
        sm=np.zeros_like(p)
        np.maximum.at(mx,(r,t),x)
        np.add.at(sm,(r,t),x)
        return mx,sm
    joint=p[r,s]*scores
    positive=p[r,s]*np.maximum(0,scores-p[r,t])
    negative=p[r,s]*np.maximum(0,p[r,t]-scores)
    src=aggregate(p[r,s])
    support,amount=aggregate(joint)
    # Propagate at most once more; remove the immediately reversed message.
    adj=np.zeros((len(test),K,K),np.float32)
    adj[r,s,t]=joint
    second=scores*np.minimum(1,np.maximum(0,amount[r,s]-adj[r,t,s]))
    return np.stack([p,*src,support,amount,amount-support,*aggregate(positive),
        *aggregate(negative),*aggregate(second),*aggregate(scores)],axis=2).astype(np.float32)

def subset(A,tr):
    lut=np.full(len(A["X"]),-1)
    lut[tr]=np.arange(len(tr))
    sel=lut[A["ij"][:,0]]>=0
    ij=A["ij"][sel].copy()
    ij[:,0]=lut[ij[:,0]]
    return dict(X=A["X"][tr],Y=A["Y"][tr],ij=ij,E=A["E"][sel])

def stacked(A,tr,te,variants=("flat","local")):
    # Fit the probability stack on predictions that did not see that question.
    x=A["X"][:,:,:56]
    features={m:np.empty((len(tr),K,14),dtype=np.float32) for m in variants}
    sub=subset(A,tr)
    for it,iv in KFold(n_splits=3,shuffle=True,random_state=SEED+7).split(tr):
        pp=predict(fit(x[tr[it]],A["Y"][tr[it]]),x[tr[iv]])
        for m in variants:
            features[m][iv]=messages(sub,it,iv,m,pp)
    p=predict(fit(x[tr],A["Y"][tr]),x[te])
    out={"context":p}
    for m in variants:
        z=messages(A,tr,te,m,p)
        train=features[m]
        clf=model().fit(train.reshape(-1,14),A["Y"][tr].ravel())
        out[m]=clf.predict_proba(z.reshape(-1,14))[:,1].reshape(-1,K)
        out["mix"+m]=.5*out[m]+.5*p
        out["boost"+m]=p+.55*z[:,:,6]+.15*z[:,:,10]
    return out

def training():
    docs,qs,info,G,sizes,D,Q,rank,ids,A=collect()
    A["Y"]=np.array([[int(any(j in g for g in q["support"])) for j in ids[i]]
                for i,q in enumerate(qs)],dtype=np.uint8)
    np.savez_compressed("pair_train.npz",**A)
    t=time.perf_counter()
    rows=[]
    for tr,va in KFold(n_splits=3,shuffle=True,random_state=SEED).split(ids):
        res=stacked(A,tr,va)
        for m,r in res.items():
            for n,a in enumerate(va):
                rows.append(record(qs[a],m,ids[a,top(r[n])],G,sizes,info["dataset"]))
    print("NESTED_TIME",round(time.perf_counter()-t,2))
    report(rows)

if __name__=="__main__":
    training()

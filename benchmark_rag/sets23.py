"""Exploratory set posterior. Fit exclusively on historical OSU labels using out-of-fold scores."""
import json
from itertools import combinations as comb
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold
from base import data
from route22 import words,load,top
from rank23 import order,bank,columns,boost,measures,predict_all
from conditional22 import model,assemble
from learn22 import fit,predict
from bridge23 import Paths

K=14
SEED=20261223
T=[np.asarray(list(comb(range(K),k))) for k in (2,3,4)]
F=np.asarray(list(comb(range(K),5)))
# Map each selectable five to all 25 hypotheses it could possibly cover.
def incidence():
    idx=[]
    ends=[]
    shift=0
    for A in T:
        lookup={tuple(row):j+shift for j,row in enumerate(A)}
        for slots in comb(range(5),A.shape[1]):
            idx.append([lookup[tuple(row)] for row in F[:,slots]])
            ends.append(slots[-1])
        shift+=len(A)
    return np.asarray(idx).T,np.array(ends)
LOOK,ENDS=incidence()

def optimize(h,sizes):
    cnt=(np.cumsum(sizes[F,np.arange(5)],axis=1)<=1024).sum(1)
    covered=(h[LOOK]*(ENDS[None,:]<cnt[:,None])).sum(1)
    return F[int(np.argmax(covered))]

def out_of_fold(a):
    x=columns(a,"all")
    ij=a["ij"]
    q,i,j=ij.T
    z=assemble(a,"local")
    P=np.zeros_like(a["Y"],dtype=float)
    L=np.zeros(len(q))
    for tr,va in KFold(3,shuffle=True,random_state=20261222).split(x):
        P[va]=predict(fit(x[tr],a["Y"][tr]),x[va])
        use=np.isin(q,tr)&(a["Y"][q,i]>0)
        v=np.isin(q,va)
        L[v]=model().fit(z[use],a["Y"][q[use],j[use]]).predict_proba(z[v])[:,1]
    return P,boost(P,ij,L)

def features(g,idx,q,D,idf,ids,logits,plain):
    Q={word:idf.get(word,0.) for word in words(q)}
    m=np.array([[Q[t] if t in g.body[j] else 0 for t in Q] for j in ids])
    w=sum(Q.values())+1.e-6
    m=m/w
    sem=D[ids]@D[ids].T
    H=idx.H[ids].copy()
    H.data[np.isin(H.indices,idx.vectorizer.transform([q]).indices)]=0.
    lex=(H@idx.sub[ids].T).toarray()
    lex=(lex+lex.T)*.5
    title=np.array([[int(v in g.edges[u]) for v in ids] for u in ids])
    pair=1-np.exp(-lex/32.)
    output=[]
    for A in T:
        size=A.shape[1]
        z=logits[A]
        p=plain[A]
        base=[np.full(len(A),size),A.max(1),A.sum(1),A.min(1),z.sum(1),z.mean(1),
              z.max(1),z.min(1),p.min(1),p.max(1),p.sum(1),np.full(len(A),len(Q)),
              np.full(len(A),plain.sum()),np.full(len(A),(plain>.15).sum())]
        cov=m[A]
        union=cov.max(1)
        raw=cov.sum(2)
        uniq=(cov*((cov>0).sum(1)[:,None,:]==1)).sum(2)
        extra=[union.sum(1),raw.sum(1),raw.min(1),raw.max(1),uniq.min(1),uniq.max(1),
               uniq.sum(1),(uniq>0).sum(1)]
        for x in (sem,pair,title,pair+.5*sem+title):
            l,r=np.triu_indices(size,1)
            links=x[A[:,l],A[:,r]]
            by_node=np.stack([links[:,(l==j)|(r==j)].max(1) for j in range(size)],axis=1)
            extra+=[links.mean(1),links.max(1),links.min(1),by_node.min(1)]
        output.append(np.column_stack(base+extra))
    return np.vstack(output).astype(np.float32)

def candidates(folder,P,U,train):
    docs,qs,info,G,sizes,D,Q,B,idf=load()
    assert str(folder["sha"])==info["input_sha256"]
    idx=Paths(docs,G,D)
    idx.sub=idx.inv.T.tocsr()
    for i,q in enumerate(qs):
        ranked=top(U[i],K)
        ids=folder["ids"][i,ranked]
        prob=P[i,ranked].clip(.00001,.99999)
        logits=np.log(prob/(1-prob))
        phi=features(G,idx,q["question"],D,idf,ids,logits,prob)
        if train:
            target=folder["Y"][i,ranked]
            n=len(q["support"])
            y=np.concatenate([(target[A].sum(1)==n)&(n==A.shape[1]) for A in T])
            yield phi,y
        else:
            yield phi,ids,sizes[ids]

def train(policy="similar"):
    a=bank("bank-dev-"+policy+"/features23.npz")
    p,u=out_of_fold(a)
    xs=[];ys=[]
    rng=np.random.default_rng(SEED)
    for x,y in candidates(a,p,u,True):
        take=y|(rng.random(len(x))<.20)
        xs.append(x[take]);ys.append(y[take])
    x,y=np.concatenate(xs),np.concatenate(ys)
    print("SETS_TRAIN",x.shape,y.sum())
    mk=lambda:HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=8,l2_regularization=1.5,
        learning_rate=.10,min_samples_leaf=55,early_stopping=False,random_state=SEED)
    return [(n,mk().fit(x[:,:n],y)) for n in (14,x.shape[1])]

def test():
    import os
    os.chdir("train")
    models=train()
    os.chdir("../test")
    a=bank("../train/bank-dev-similar/features23.npz")
    b=bank("bank-fresh-similar/features23.npz")
    pred=predict_all(a,b,("all",))
    P,U=pred["all"],pred["all+"]
    qs=data()[1]
    sizes=np.load("arrays/features.npz")["sizes"]
    base=order(b["ids"],U)
    results={}
    for i,(x,ids,cost) in enumerate(candidates(b,P,U,False)):
        assert np.array_equal(ids,base[i,:K])
        # Exact set weight under independent marginals, up to normalization.
        independent=np.exp(x[:,4]-x[:,4].max())
        scores={"independent":independent/independent.sum()}
        for n,m in models:
            v=m.predict_proba(x[:,:n])[:,1]
            # Invert 20% negative sampling, then condition on the hypothesis space.
            v=v/(5.-4.*v)
            v=v/(v.sum()+1.e-12)
            scores["set"+str(n)]=v
            scores["blend"+str(n)]=.5*(scores["independent"]+v)
        for k,w in scores.items():
            choice=ids[optimize(w,cost)]
            rest=[j for j in base[i] if j not in choice]
            results.setdefault(k,[]).append(list(choice)+rest)
    results["oldorder"]=base
    for k,j in results.items():
        v=measures(qs,sizes,np.asarray(j))
        print("SET23",k,*np.round(100*v.mean(0)[:5],4))

if __name__=="__main__":
    test()

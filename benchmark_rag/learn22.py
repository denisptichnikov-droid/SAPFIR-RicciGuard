"""Cycle 2. A small supervised reranker for shared title-graph candidates.
Only fit() and the final scorer receive relevance annotations. Graph and
numeric attributes are based on documents and the raw question only.
"""
import argparse
import time
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold
from route22 import load, record, report, step, anchors, top, tokens, words
K=64
SEED=20261222

def ranks(v):
    r=np.empty(len(v),np.int32)
    r[top(v,len(v))]=np.arange(len(v))
    return r

def fraction(total,weights,terms):
    return sum(weights[t] for t in weights.keys() & terms)/total

def features(G,D,q,d,b,idf,*,candidate_ids=None):
    rrf,exact,base=anchors(G,q,d,b)
    mass=step(G,D,q,d,base,idf)
    scores={name:base+v for name,v in mass.items()}
    plain={"dense":top(d),"bm25":top(b),"rrf":top(rrf),"anchor":top(base),
           **{name:top(x) for name,x in scores.items()}}
    # All learned systems rescore this identical list. Short second expansion
    # follows the best mentions for candidate generation only.
    seed=top(base,20)
    mixed=base+.5*mass["weighted"]+.5*mass["residual"]
    second=np.zeros(len(d))
    for i in top(mixed,20):
        if not G.edges[i]:continue
        js=np.fromiter(G.edges[i],dtype=int)
        w=np.array([v[0] for v in G.edges[i].values()])*(1+G.degree[js])**(-.35)
        second[js]+=mixed[i]*w/w.sum()
    # Reserve the leading documents from each score. Never inject gold.
    ids=list(dict.fromkeys([int(j) for key in ("anchor","weighted","residual","project","dense","bm25")
                                       for j in plain[key]]+
                            top(mixed+.35*second,K).tolist()))[:K]
    ids=np.array(ids if candidate_ids is None else candidate_ids)
    assert ids.shape==(K,) and len(set(ids))==K
    weights={w:float(idf.get(w,0.)) for w in set(words(q))}
    total=sum(weights.values())+1.e-6
    def cov(terms):return fraction(total,weights,terms)
    title=[set(G.title[j]) for j in ids]
    coverage=np.array([cov(G.body[j]) for j in ids])
    tcov=np.array([cov(t) for t in title])
    tf=np.array([len(t & weights.keys())/max(1,len(t-{"the","of","a","and","in"})) for t in title])
    count=len(weights)
    local=np.column_stack([d[ids],d.max()-d[ids],ranks(d)[ids],
           b[ids]/max(1,b.max()),b[ids]/total,ranks(b)[ids],rrf[ids],base[ids],
           ranks(base)[ids],exact[ids],tcov,tf,coverage,
           [len(G.body[j]) for j in ids],[len(t) for t in title],
           np.full(K,count),np.full(K,(exact>0).sum()),np.full(K,base.max())])
    simple=np.column_stack([G.degree[ids],G.incoming[ids],
          mass["walk"][ids],mass["weighted"][ids],scores["weighted"][ids],ranks(scores["weighted"])[ids]])
    sim=D[ids]@D[ids].T
    # Candidate-conditioned graph; row i sends support to column j.
    N=K
    where={j:i for i,j in enumerate(ids)}
    A=np.zeros((N,N))
    sent=np.zeros_like(A)
    forward=np.zeros_like(A)
    rarity=np.zeros_like(A)
    gain=np.zeros_like(A)
    pos=np.ones_like(A)*999
    for i,u in enumerate(ids):
        rem=weights.keys()-title[i]
        z=sum(weights[t] for t in rem)+1.e-6
        for v,(w,fw,num,p,st) in G.edges[u].items():
            j=where.get(v)
            if j is None:continue
            A[i,j]=w
            forward[i,j]=fw
            pos[i,j]=p+20*num
            sent[i,j]=sum(weights[t] for t in rem & st)/z
            rarity[i,j]=cov(st-title[i]-title[j])
            gain[i,j]=cov(G.body[v]-G.body[u])
    link=A>0
    S=A*(1+G.degree[ids])**(-.35)
    norm=S/(S.sum(1,keepdims=True)+.08)
    B=base[ids]
    h=B[:,None]
    p=norm*h
    src=p.argmax(0)
    idx=np.arange(K)
    valid=link.any(0)
    chosen=lambda v: np.where(valid,v[src,idx],0.)
    one=np.column_stack([p.sum(0),p.max(0),link.sum(0),
        (h*link).max(0), (h*A).max(0),(h*forward).max(0),
        (exact[ids,None]*link).max(0),chosen(A),chosen(forward),chosen(pos),
        np.where(valid,B[src],0.),np.where(valid,coverage[src],0.),
        (h*link*coverage[:,None]).max(0)])
    x=d[ids]
    rho=(x[None,:]-x[:,None]*sim)/np.sqrt(np.maximum(1.e-5,(1-x[:,None]**2)*(1-sim**2)))
    rho=np.clip(rho,-1,1)*link
    gated=S*(.12+sent)*(.13+gain+.3*coverage[None,:])*np.exp(3*rho)
    P=gated/(gated.sum(1,keepdims=True)+.01)
    context=np.column_stack([mass["residual"][ids],mass["project"][ids],
             *[v for mat in (sent,rarity,gain,rho,link*sim)
             for v in (chosen(mat),(h*link*mat).max(0),(p*mat).max(0))],
             (P*h).max(0),(P*h).sum(0)])
    # Non-backtracking transport. M[i,j] is path mass at i -> j.
    flow=P*h
    walk=[]
    for _ in range(2):
        flow=P*np.maximum(0,flow.sum(0)[:,None]-flow.T)
        walk.extend([flow.sum(0),flow.max(0)])
    plain["twostep"]=top(mixed+.35*second)
    plain["gate"]=ids[top(B+(P*h).sum(0)+.55*walk[0]+.3*walk[2])]
    multi=np.column_stack([second[ids],*walk])
    blocks=[local,simple,one,context,multi]
    cuts=np.cumsum([v.shape[1] for v in blocks])
    X=np.column_stack(blocks).astype(np.float32)
    assert np.isfinite(X).all()
    return plain,ids,X,cuts

def classifier():
    return HistGradientBoostingClassifier(learning_rate=.10,max_iter=95,max_leaf_nodes=12,
            min_samples_leaf=35,l2_regularization=1.5,early_stopping=False,random_state=SEED)

def fit(X,Y):
    return classifier().fit(X.reshape(-1,X.shape[-1]),Y.ravel())

def predict(model,x):
    return model.predict_proba(x.reshape(-1,x.shape[-1]))[:,1].reshape(-1,K)

def run():
    docs,qs,info,G,sizes,D,Q,B,idf=load()
    t=time.perf_counter()
    rank=[]
    ids=[]
    X=[]
    for a,q in enumerate(qs):
        simple,candidates,features_i,cuts=features(G,D,q["question"],Q[a]@D.T,B[a],idf)
        rank.append(simple)
        ids.append(candidates)
        X.append(features_i)
    X=np.array(X)
    ids=np.array(ids)
    print("FEATURES",X.shape,"cuts",cuts,"seconds",round(time.perf_counter()-t,3))
    methods=dict(zip(("node","simple","edge","context","path"),cuts))
    t=time.perf_counter()
    pred={}
    # FIT_MODE
    Y=np.array([[int(any(j in g for g in q["support"])) for j in ids[i]]
                for i,q in enumerate(qs)],dtype=np.uint8)
    np.savez_compressed("train.npz",X=X,Y=Y,cuts=cuts)
    for name,c in methods.items():
        prob=np.zeros((len(qs),K))
        for tr,va in KFold(n_splits=3,shuffle=True,random_state=SEED).split(X):
            model=fit(X[tr,:,:c],Y[tr])
            prob[va]=predict(model,X[va,:,:c])
        pred[name]=prob
    # END_FIT
    print("FIT_PREDICT_SECONDS",round(time.perf_counter()-t,2))
    for name,prob in pred.items():
        for i in range(len(qs)):
            rank[i][name]=ids[i,top(prob[i])]
    rows=[]
    for i,q in enumerate(qs):
        for m,v in rank[i].items():
            rows.append(record(q,m,v,G,sizes,info["dataset"]))
    print("POOL_CEILING",round(np.mean([all(set(g).intersection(ids[i]) for g in q["support"])
          for i,q in enumerate(qs)])*100,3))
    report(rows)

if __name__=="__main__":
    run()

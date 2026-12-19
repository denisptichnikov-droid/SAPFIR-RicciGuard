"""Label-free dense search and fixed-budget passage graph baselines."""
import time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from passage_graph import navigation_graph
from base import data, encoder, save


def pairs(X,k):
    n=X.shape[0]
    kept={}
    for start in range(0,n,128):
        scores=X[start:start+128] @ X.T
        if hasattr(scores,"toarray"):
            scores=scores.toarray()
        for row,v in enumerate(scores):
            i=start+row
            v[i]=-np.inf
            # stable order over the common deterministic permutation
            for j in np.argsort(-v,kind="stable")[:k]:
                if v[j]<=0: break
                edge=(min(i,int(j)),max(i,int(j)))
                kept[edge]=max(kept.get(edge,0.),float(v[j]))
    return [(u,v,w) for (u,v),w in sorted(kept.items())]


def pagerank(n,edges,seed,alpha=.85):
    a,b,w=map(np.asarray,zip(*edges))
    A=csr_matrix((w,(a,b)),shape=(n,n))
    A=A+A.T
    degree=np.asarray(A.sum(1)).ravel()
    dangling=degree==0
    M=A.multiply(1/np.where(dangling,1,degree)[:,None]).T.tocsr()
    out=[]
    for start in range(0,len(seed),128):
        V=seed[start:start+128].T.copy(order="C")
        Y=V.copy()
        for _ in range(24):
            Y=alpha*(M@Y)+V*((1-alpha)+alpha*Y[dangling].sum(0))
        assert np.allclose(Y.sum(0),1.,atol=2e-6)
        for v in Y.T:
            out.append(np.argsort(-v,kind="stable")[:5].tolist())
    cnt=connected_components(A,directed=False,return_labels=False)
    return out,dict(edges=len(edges),isolates=int(dangling.sum()),components=int(cnt))


def run():
    docs,queries,info=data()
    n=len(docs)
    emb=encoder()
    t=time.perf_counter()
    D=emb.encode(docs,normalize_embeddings=True,batch_size=64,show_progress_bar=False)
    Q=emb.encode([q["question"] for q in queries],normalize_embeddings=True,batch_size=64,show_progress_bar=False)
    sim=Q@D.T
    ids=np.argsort(-sim,kind="stable")[:,:5].copy()
    elapsed=time.perf_counter()-t
    save("rag",ids,info,dict(doc_query_seconds=elapsed))
    seed=np.zeros(sim.shape)
    rows=np.arange(len(Q))[:,None]
    seed[rows,ids]=softmax(sim[rows,ids].astype(float)/.1,axis=1)
    del sim
    def measure(name,edges,t0):
        rankings,stats=pagerank(n,edges,seed)
        stats.update(seconds=time.perf_counter()-t0,dense_seconds=elapsed)
        save(name,rankings,info,stats)
    t0=time.perf_counter()
    measure("denseknn",pairs(D,2),t0)
    t0=time.perf_counter()
    X=TfidfVectorizer(lowercase=True,stop_words="english",smooth_idf=True,
                      norm="l2",dtype=np.float64).fit_transform(docs)
    knn=pairs(X,2)
    B=len(knn)
    measure("knn",knn,t0)
    candidates=pairs(X,32)
    assert all(w>0 for _,_,w in candidates)
    for name,p,r in [("global",False,False),("protect",True,False),("hybrid",True,True)]:
        t0=time.perf_counter()
        G=navigation_graph(n,candidates,B,protect=p,normalize=r)
        assert len(G)==B
        measure(name,[(i,j,v) for i,j,_,v,_ in G],t0)
        if name=="hybrid":
            # Same edge selection with raw transitions disentangles scoring from construction.
            measure("hybridW",[(i,j,w) for i,j,w,_,_ in G],time.perf_counter())


if __name__=="__main__":
    run()

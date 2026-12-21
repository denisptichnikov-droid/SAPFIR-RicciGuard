"""Previous kNN, controlled degree-normalized topology and the prior hybrid."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.special import softmax
from run_graphs import pairs, pagerank
from passage_graph import navigation_graph

def controls(docs,D,Q):
    sim=Q@D.T
    idx=np.argsort(-sim,kind="stable")[:,:5].copy()
    seed=np.zeros(sim.shape)
    rows=np.arange(len(Q))[:,None]
    seed[rows,idx]=softmax(sim[rows,idx].astype(float)/.1,axis=1)
    del sim
    X=TfidfVectorizer(lowercase=True,stop_words="english",smooth_idf=True,
                      norm="l2",dtype=np.float64).fit_transform(docs)
    n=len(docs)
    K=pairs(X,2)
    C=pairs(X,32)
    def norm(degrees_from):
        z=np.zeros(n)
        for i,j,w in degrees_from:
            z[i]+=w
            z[j]+=w
        return [(i,j,w/(z[i]*z[j])**.5) for i,j,w in K]
    H=navigation_graph(n,C,len(K),protect=True,normalize=True)
    graphs={"knn":K,"knnLocal":norm(K),"knn32":norm(C),
            "oldHybrid":[(i,j,v) for i,j,w,v,p in H]}
    results={}
    for m,edges in graphs.items():
        results[m],stats=pagerank(n,edges,seed)
        print("GRAPH",m,stats)
    return results

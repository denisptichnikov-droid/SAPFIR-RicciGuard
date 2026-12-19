"""Descriptive link checks on the full lexical graphs, after all edges are fixed."""
from collections import Counter
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from base import data
from run_graphs import pairs
from passage_graph import navigation_graph


def topology(n, edges, queries):
    neighbors=[set() for _ in range(n)]
    for i,j,*_ in edges:
        neighbors[i].add(j)
        neighbors[j].add(i)
    a,b=zip(*[(i,j) for i,j,*_ in edges])
    A=csr_matrix((np.ones(len(a)),(a,b)),shape=(n,n))
    components,labels=connected_components(A,directed=False)
    counts=Counter()
    for q in queries:
        assert all(len(group)==1 for group in q["support"])
        gold={group[0] for group in q["support"]}
        assert len(gold)==len(q["support"])>=2
        reached={min(gold)}
        for _ in range(len(gold)-1):
            reached |= set.union(*(neighbors[v] for v in reached)) & gold
        counts["connected_induced"] += int(reached==gold)
        counts["same_component"] += int(len({int(labels[v]) for v in gold})==1)
        if len(gold)==2:
            counts["two_supports"] += 1
            counts["direct_pair"] += int(reached==gold)
    return dict(n=len(queries), edges=len(edges), components=components,
                isolates=sum(not s for s in neighbors),
                largest_component=int(np.bincount(labels).max()), **counts)


def run():
    docs,queries,info=data()
    X=TfidfVectorizer(lowercase=True,stop_words="english",smooth_idf=True,
                      norm="l2",dtype=np.float64).fit_transform(docs)
    edges=pairs(X,2)
    B=len(edges)
    n=len(docs)
    candidates=pairs(X,32)
    for name,p,r in [("knn",None,None),("global",False,False),("protect",True,False),("hybrid",True,True)]:
        if p is not None:
            edges=navigation_graph(n,candidates,B,protect=p,normalize=r)
        assert len(edges)==B
        print("TOPOLOGY",json.dumps(dict(dataset=info["dataset"],method=name,**topology(n,edges,queries))))


if __name__=="__main__":
    run()

"""Shared helpers: MultiHop-RAG corpus graph (TF-IDF kNN) for indexing experiments."""
import sys, json, hashlib
from pathlib import Path
WT = Path.home()/"ricciguard/wt_transfer"
sys.path.insert(0, str(WT))
import numpy as np, networkx as nx
from expansion.docs import multihop as mh

OUT = Path(__file__).resolve().parent/"out"
OUT.mkdir(exist_ok=True)

def data():
    q, c = mh.source()
    return q, c

def tfidf_matrix(corpus, texts=None):
    """Dense L2-normalised TF-IDF vectors, same weighting as the colleague's vectorizer."""
    vec = mh.vectorizer(corpus)
    vs = [vec(t) for t in (texts if texts is not None else corpus)]
    vocab = sorted({t for v in [vec(d) for d in corpus] for t in v})
    idx = {t: i for i, t in enumerate(vocab)}
    X = np.zeros((len(vs), len(vocab)))
    for r, v in enumerate(vs):
        for t, w in v.items():
            if t in idx: X[r, idx[t]] = w
    return X, vec, idx

def knn_graph(X, k):
    S = X @ X.T
    np.fill_diagonal(S, -np.inf)
    g = nx.Graph(); g.add_nodes_from(range(len(X)))
    for i in range(len(X)):
        # ties by index, as in the colleague's code
        order = sorted(range(len(X)), key=lambda j: (-round(S[i, j], 12), j))[:k]
        g.add_edges_from((i, j) for j in order)
    return g

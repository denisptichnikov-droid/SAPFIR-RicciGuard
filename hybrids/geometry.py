"""Label-free costs on an observed unit graph. Large scores are cut first."""
import networkx as nx
import numpy as np
from scipy.special import rel_entr
from scipy.stats import rankdata

from mixing.rules import choices
from multiscale import Lipschitz

NAMES = ("w4","w16","w96","tv4","tv16","fisher4","js4","diff4","resistance",
         "forman","local","geo4","multi","w_fisher","tv_fisher","tv_contrast",
         "w_contrast","ppr")
GRID = (1,2,4,8,16)


def fisher(p,q):
    """Fisher–Rao distance divided by pi. Chord form is stable near equality."""
    chord = np.linalg.norm(np.sqrt(p)-np.sqrt(q),axis=1)
    return 4*np.arcsin(np.clip(chord/2,0,1))/np.pi


def local_ranks(a,d,walks,edges,active):
    """Choose a scale by variance over modes, then compare TV at equal time."""
    eig,vec = np.linalg.eigh(a/np.sqrt(d[:,None]*d[None,:]))
    lam = np.clip((eig[:-1]+1)/2,0,1)
    phi = vec[:,:-1]/np.sqrt(d[:,None])
    i,j = np.array(active).T
    weights = (phi[i]-phi[j])**2
    weights /= weights.sum(1,keepdims=True)
    powers = lam[:,None]**np.array(GRID)
    variances = weights@(powers**2) - (weights@powers)**2
    best = np.argmax(variances.round(12),axis=1)
    u,v = np.array(edges).T
    which = {e:k for k,e in enumerate(edges)}
    positions = [which[e] for e in active]
    ranks = []
    for t in GRID:
        tv = np.abs(walks[t][u]-walks[t][v]).sum(1)/2
        ranks.append((rankdata(tv.round(12))[positions]-.5)/len(edges))
    return np.array(ranks)[best,np.arange(len(active))]


def component(h,active):
    nodes = sorted(h)
    n = len(nodes)
    pos = {v:i for i,v in enumerate(nodes)}
    a = nx.to_numpy_array(h,nodelist=nodes,weight=None)
    d = a.sum(1)
    edges = [tuple(e) for e in np.argwhere(np.triu(a,1))]
    pairs = [(pos[x],pos[y]) for x,y in active]
    i,j = np.array(pairs).T
    tc = choices(h)["contrast"]
    requested = set(GRID) | {tc,96}
    walks = {}
    mat = np.eye(n)
    prob = nx.to_scipy_sparse_array(h,nodelist=nodes,weight=None,
                                    dtype=float,format="csr").multiply(1/d[:,None]).tocsr()
    for t in range(1,max(requested)+1):
        mat = (mat + prob@mat)/2
        if t in requested:
            walks[t] = mat
    dual = Lipschitz(n,edges)
    w,tv,fr = {},{},{}
    for t in sorted({4,16,96,tc}):
        p,q = walks[t][i],walks[t][j]
        delta = p-q
        w[t] = np.array([dual.solve(row) for row in delta])
        tv[t] = np.abs(delta).sum(1)/2
        fr[t] = fisher(p,q)
    p,q = walks[4][i],walks[4][j]
    mid = (p+q)/2
    js = np.maximum(0,(rel_entr(p,mid)+rel_entr(q,mid)).sum(1)/2)
    diff = np.linalg.norm((p-q)/np.sqrt(d/d.sum()),axis=1)
    green = np.linalg.inv(np.diag(d)-a+1/n)
    res = green[i,i]+green[j,j]-2*green[i,j]
    restart = .15*np.linalg.inv(np.eye(n)-.85*a/d[:,None])
    price = 1-(restart[i,j]+restart[j,i])/2
    geo = np.cbrt(w[4]*tv[4]*fr[4])
    multi = np.sqrt(geo*np.cbrt(w[16]*tv[16]*fr[16]))
    out = dict(w4=w[4],w16=w[16],w96=w[96],tv4=tv[4],tv16=tv[16],
               fisher4=fr[4],js4=np.sqrt(js),diff4=diff,resistance=res,
               forman=d[i]+d[j]-4,local=local_ranks(a,d,walks,edges,pairs),
               geo4=geo,multi=multi,w_fisher=np.sqrt(w[4]*fr[4]),
               tv_fisher=np.sqrt(tv[4]*fr[4]),tv_contrast=tv[tc],
               w_contrast=w[tc],ppr=price)
    assert tuple(out)==NAMES
    return out


def edge_scores(g,edges):
    if g.is_directed() or g.is_multigraph() or nx.number_of_selfloops(g):
        raise ValueError("need a simple undirected graph")
    edges = sorted(set(edges))
    if not all(x<y and g.has_edge(x,y) for x,y in edges):
        raise ValueError("use ordered graph edges")
    scores = {m:{} for m in NAMES}
    for block in nx.connected_components(g):
        active = [e for e in edges if e[0] in block]
        if not active:
            continue
        vals = component(g.subgraph(block),active)
        for m,row in vals.items():
            assert np.isfinite(row).all()
            scores[m].update((e,round(float(x),12)) for e,x in zip(active,row,strict=True))
    return scores

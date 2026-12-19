"""Construct a sparse, undirected *navigation* graph from positive similarities.
No output edge is an extracted fact. Only NumPy is needed.
"""
import numpy as np


def navigation_graph(n, triples, budget=None, floor=0., seed=20261219,
                     protect=True, normalize=True):
    """Return list (u, v, original_weight, routing_weight, protected).

    triples are (u,v,similarity); vertex IDs are 0..n-1. Duplicate pairs
    collapse via max. A shared random priority resolves ties independently
    of IDs. A protective pass gives each nonisolated vertex its strongest
    incident link. Reject insufficient budgets rather than silently dropping
    protected edges. O(m log m) time, O(m+n) storage after candidate generation.
    """
    if n < 1 or floor < 0:
        raise ValueError("Require n>=1 and floor>=0")
    if budget is None:
        budget=n-1
    if budget<0:
        raise ValueError("Require nonnegative budget")
    pairs={}
    for u,v,w in triples:
        i,j=sorted((int(u),int(v)))
        if not (0<=i<=j<n) or not np.isfinite(w):
            raise ValueError("Invalid vertex or score")
        if i!=j and w>floor:
            pairs[i,j]=max(pairs.get((i,j),0.),float(w))
    if not pairs or budget==0 and not protect:
        return []
    edges=sorted(pairs)
    i,j=np.array(edges).T
    w=np.array([pairs[e] for e in edges])
    d=np.bincount(i,weights=w,minlength=n)+np.bincount(j,weights=w,minlength=n)
    s=w/np.sqrt(d[i]*d[j]) if normalize else w
    tie=np.random.default_rng(seed).random(len(w))
    keep=set()
    if protect:
        seen=set()
        for k in np.lexsort((tie,-np.round(w,12))):
            a,b=edges[k]
            if a not in seen or b not in seen:
                keep.add(k)
                seen.update((a,b))
        if len(keep)>budget:
            raise ValueError(f"{len(keep)} protected edges exceed budget {budget}")
    anchor=keep.copy()
    order=np.lexsort((tie,-np.round(s,12)))
    for k in order:
        if len(keep)>=budget: break
        keep.add(k)
    return [(*edges[k],float(w[k]),float(s[k]),k in anchor) for k in order if k in keep]


def selftest():
    triples=[(0,1,.8),(1,0,.7),(0,2,.61),(1,2,.55),(2,3,.01),(3,3,1.),(1,4,0.)]
    G=navigation_graph(5,triples,3)
    assert len(G)==3 and {v for row in G for v in row[:2]}==set(range(4))
    assert next(e for e in G if e[:2]==(0,1))[2]==.8
    try: navigation_graph(5,triples,1)
    except ValueError: pass
    else: raise AssertionError("budget")
    assert len(navigation_graph(5,[],4))==0
    assert len(navigation_graph(5,triples,4,floor=.62))==1
    rng=np.random.default_rng(312)
    for n in range(2,30):
        i,j=np.triu_indices(n,1)
        w=rng.integers(0,4,len(i))
        G=navigation_graph(n,zip(i,j,w))
        assert len(G)<=n-1
        assert {k for e in G for k in e[:2]}==set(i[w>0])|set(j[w>0])
    print("Navigation checks passed")


if __name__=="__main__":
    selftest()

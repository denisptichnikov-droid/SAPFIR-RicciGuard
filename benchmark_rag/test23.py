"""Check the coverage optimizer by enumerating every possible admitted prefix."""
from itertools import combinations
import numpy as np
from sets23 import K,T,optimize
from route22 import pack

def main():
    rng=np.random.default_rng(20261222)
    for rep in range(10):
        w=rng.random(sum(len(a) for a in T))
        if rep==0:w[:]=0
        if rep==1:w[10:]=0
        dist={tuple(q):v for q,v in zip([t for a in T for t in a],w)}
        sizes=rng.integers(10,580,size=(K,5))
        if rep==2:sizes[:]=5000
        if rep==3:sizes[:]=20
        if rep==4:sizes[:]=256
        def value(selection):
            k,_=pack(selection,sizes)
            return sum(dist[t] for n in (2,3,4) for t in combinations(selection[:k],n))
        result=optimize(w,sizes)
        assert np.isclose(value(result),max(value(s) for s in combinations(range(K),5)),atol=1.e-12)
    print("10 independent exhaustive checks passed")

if __name__=="__main__":
    main()

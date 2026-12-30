"""Exact integer witnesses for the 14 candidate, five slot degree game."""
from itertools import product, permutations,combinations
from math import comb,factorial,prod
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment, milp, Bounds, LinearConstraint
import json
from pathlib import Path
N=14
K=5
def profiles(s):
    # Recursively split current Venn cells as one labelled block is added.
    # Canonicalize only at the end. Count labelled families independently.
    def rec(c,i):
        if i==s:
            yield c
            return
        def extend(l,r,x):
            if l==len(c):
                if not r:
                    yield from rec(tuple(z-w for z,w in zip(c,x))+tuple(x),i+1)
                return
            for y in range(max(0,r-sum(c[l+1:])),min(r,c[l])+1):
                yield from extend(l+1,r-y,x+[y])
        yield from extend(0,K,[])
    yield from rec((N,),0)
def maps(s):
    return [tuple(sum(((mask>>j)&1)<<i for i,j in enumerate(p)) for mask in range(1<<s))
            for p in permutations(range(s))]
def grouped(s):
    P=maps(s);seen=set();count=0;total=0
    for c in profiles(s):
        count+=1
        total+=factorial(N)//prod(factorial(z) for z in c)
        if c in seen:continue
        seen.update(tuple(c[z] for z in p) for p in P)
        yield c
    assert total==comb(N,K)**s
    print("ORDERED",s,count,total)
def bad(c):
    # Hall on doubled complement. A permutation certificate means zero payoff.
    X=np.repeat(np.arange(len(c)),c)
    price=((X[:,None]&X[None,:])!=0)|np.eye(N,dtype=bool)
    i,j=linear_sum_assignment(price.astype(float))
    if not price[i,j].any():return None
    return X
def solve4(X):
    # Choose hidden five and a 2-regular multigraph without crossing edges.
    # Every output catches at most one edge in the multigraph.
    s=4;E=list(combinations(range(N),2))
    inc=np.array([[int(v in e) for e in E] for v in range(N)])
    S=np.array([[int(bool((X[a]&X[b])>>j&1)) for a,b in E] for j in range(s)])
    B=set()
    for T in combinations(range(N),K):
        key=tuple(X[list(T)])
        if key in B:continue
        B.add(key)
        ok=np.array([(u in T)==(v in T) for u,v in E],int)
        if any(sum(bool((X[v]>>j)&1) for v in T)>3 for j in range(4)):continue
        sol=milp(np.zeros(len(E)),integrality=1,bounds=Bounds(0,ok*2),
             constraints=[LinearConstraint(inc,2,2),LinearConstraint(S,0,1)])
        if sol.success:
            y=np.rint(sol.x).astype(int)
            assert np.all(y>=0) and np.all(y<=2*ok)
            assert np.all(inc@y==2) and np.all(S@y<=1)
            assert sum(y[i] for i,(u,v) in enumerate(E) if u in T and v in T)==5
            return [list(T),[list(e) for j,e in enumerate(E) for _ in range(y[j])]]
    return None

if __name__=="__main__":
    cert={}
    for s in [3,4]:
        count=pos=miss=0
        for c in grouped(s):
            count+=1
            X=bad(c)
            if X is None:continue
            pos+=1
            assert s==4
            w=solve4(X)
            if not w:
                print("NO",c,flush=True)
                miss+=1
            else:
                cert[",".join(map(str,c))]=w
        print("ORBIT",s,count,pos,miss)
    Path("witness30.json").write_text(json.dumps(cert,separators=(",",":"))+"\n")
    assert not miss

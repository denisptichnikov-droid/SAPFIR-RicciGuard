"""Stand-alone proof checker. Pure Python 3, no solver or project imports."""
from math import comb, factorial, prod
from collections import Counter
from itertools import permutations
from pathlib import Path
import json

def choices(s,k,n):
    # Enumerate counts for masks containing two or more labels. The remainder
    # (singleton and empty masks) is uniquely determined by the block sizes.
    L=sorted([x for x in range(1<<s) if x.bit_count()>1],
             key=lambda x:-x.bit_count())
    c=[0]*(1<<s)
    def step(i,left):
        if i==len(L):
            for j in range(s):c[1<<j]=left[j]
            c[0]=0
            c[0]=n-sum(c)
            if c[0]>=0:yield tuple(c)
        else:
            x=L[i]
            bit=[(x>>j)&1 for j in range(s)]
            for a in range(min(v for v,b in zip(left,bit) if b)+1):
                c[x]=a
                yield from step(i+1,tuple(v-a*b for v,b in zip(left,bit)))
    yield from step(0,(k,)*s)

def masks(c):
    return [i for i,n in enumerate(c) for _ in range(n)]

def zero(c):
    # A perfect matching of two copies of the vertex set is verified here.
    X=masks(c)
    match={}
    def add(i,used):
        for j,y in enumerate(X):
            if i==j or X[i]&y or j in used:continue
            used.add(j)
            if j not in match or add(match[j],used):
                match[j]=i
                return True
        return False
    if not all(add(i,set()) for i in range(len(X))):return False
    assert sorted(match.values())==list(range(len(X)))
    assert all(i!=j and not X[i]&X[j] for j,i in match.items())
    return True

def key(c,perms):
    return min(tuple(c[j] for j in a) for a in perms)

def game(n=14,k=5,s=4,records=None):
    perms=[tuple(sum(((mask>>j)&1)<<i for i,j in enumerate(p)) for mask in range(1<<s))
            for p in permutations(range(s))]
    done=set();valid=set();nz=cnt=labelled=0
    if records:
        for record,(T,E) in records.items():
            c=tuple(map(int,record.split(',')))
            assert len(c)==(1<<s) and min(c)>=0 and sum(c)==n
            X=masks(c)
            assert all(sum(x>>l&1 for x in X)==k for l in range(s))
            assert len(set(T))==k and all(i in range(n) for i in T)
            assert Counter(j for e in E for j in e)==Counter({j:2 for j in range(n)})
            assert all(i!=j and (i in T)==(j in T) for i,j in E)
            assert sum(i in T and j in T for i,j in E)==k
            assert all(sum((X[i]&X[j])>>l&1 for i,j in E)<=1 for l in range(s))
            valid.add(key(c,perms))
    for c in choices(s,k,n):
        cnt+=1
        labelled+=factorial(n)//prod(factorial(i) for i in c)
        orbit=key(c,perms)
        if orbit in done:continue
        done.add(orbit)
        if zero(c):continue
        nz+=1
        if records is not None:assert orbit in valid
    if records is not None:assert nz==len(valid)
    assert labelled==comb(n,k)**s
    return cnt,len(done),nz,labelled

if __name__=="__main__":
    path=Path(__file__).with_name("witness30.json")
    z=game(s=3,records={})
    f=game(records=json.loads(path.read_text()))
    print("Three",z,"Four",f)
    assert z[:3]==(149,49,0) and f[:3]==(14891,986,12)
    # Independent check of exceptions and of the zero side of the theorem.
    total=0
    for s in [2,3,4]:
        for k in range(2,7):
            for n in range(2*k, s*k+2):
                predicted=(n-2)//(k-1)+1
                if n==3*k-1 and k%2==0:predicted=3
                _,_,positive,_=game(n,k,s)
                assert bool(positive)==(s>=predicted),(n,k,s,positive)
                total+=1
    print("Extra graph checks",total)

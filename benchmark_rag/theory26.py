"""Finite witnesses for complete evidence recovery. Python 3.11 and numpy.
All proof checks use rational numbers or integers. Floats only for choosing
a feasible partition size and for readable output. No numerical fitting.
"""
from fractions import Fraction as Q
from math import comb as C, ceil, factorial
from itertools import combinations as sets
from collections import defaultdict
from pathlib import Path
import numpy as np
import csv,sys
def c(a,b):return C(a,b) if a>=b>=0 else 0
def lead(n,k,r,t):
    j=t*(k+1)//r
    v=C(j,t)*C(k-j,r-t)
    assert v==max(c(i,t)*c(k-i,r-t) for i in range(k+1))
    return Q(C(r,t)*v,C(k,t)*C(n,r-t))

def layers(n,k,r,t,a):
    # Compress U to (|U|,|U intersect T|). Assume a >= k+t.
    b=n-a
    assert a>=k+t and b>=r
    x={(t,z):Q(int(z<t)) for z in range(t+1)}
    marginal={t:Q(1)}
    for j in reversed(range(t)):
        M=[]
        for z in range(j+1):
            M.append(sum(c(r-h,t-j)*c(k-z,i)*c(a-k-j+z,h-j-i)*x[h,z+i]
                         for h in range(j+1,t+1) for i in range(h-j+1)))
        marginal[j]=max(M)/C(b,t-j)
        for z in range(j+1):
            x[j,z]=(max(M)-M[z])/C(r-j,t-j)
            assert x[j,z]>=0
    return x,marginal

def upper(n,k,r,t,a):
    x,m=layers(n,k,r,t,a)
    b=n-a
    ex=[sum(C(k,z)*C(a-k,h-z)*x[h,z] for z in range(h+1))/C(a,h) for h in range(t+1)]
    W=Q(C(k,t),C(r,t))
    ratio=[Q(c(i,r),C(a,r))+sum(c(i,h)*c(k-i,r-h)*ex[h]/C(b,r-h)
                for h in range(t+1))/W for i in range(max(k-b,0),k+1)]
    return min(Q(1),max(ratio)),max(m.values())

def uniform(n,k,r,t):
    b=n-k
    d=r-t
    assert b-t+1>=k*d
    alpha={}
    for j in reversed(range(t)):
        u=b-t+j
        residual=Q(1)-sum(c(k-j,s)*c(u,d-s)*alpha[j+s] for s in range(1,t-j))
        exact=sum((-1)**s*C(d+s-1,s)*Q(factorial(k-j)*factorial(u),
            factorial(k-j-s)*factorial(u+s)) for s in range(t-j))
        assert residual==exact and 0<=exact<=1
        alpha[j]=residual/C(u,d)
    return alpha

def expand(n,k,r,t,a=None):
    # Build individual edge weights. Check every marginal by direct addition,
    # every cut by Boolean enumeration for odd r, every feasible k-subset.
    A=set(range(a or k))
    if a is not None:
        x,m=layers(n,k,r,t,a)
    else:
        alpha=uniform(n,k,r,t)
        m=[Q(1)]*(t+1)
    outputs=[]
    for T in (set(range(k)), set(range(1,1+k))):
        marg=defaultdict(Q)
        weights={}
        for e in sets(range(n),r):
            h=len(A.intersection(e))
            z=len(T.intersection(e))
            if z==r:v=Q(1,C(k-t,r-t))
            elif a is None:v=alpha.get(z,Q(0))
            elif h<=t:v=x[h,z]/C(n-a,r-h)
            else:v=Q(0)
            assert v>=0
            weights[e]=v
            for D in sets(e,t):marg[D]+=v
        assert all(marg[D]==m[len(A.intersection(D))] for D in sets(range(n),t))
        W=Q(C(k,t),C(r,t))
        opt=max(sum(weights[e] for e in sets(S,r)) for S in sets(range(n),k))
        assert opt>=W
        if max(m.values() if a is not None else m)==1: assert opt==W
        cut=None
        if r%2==1 and t==r-1:
            inner=[Q(0)]*(1<<n)
            for e,v in weights.items():inner[sum(1<<j for j in e)]=v
            for j in range(n):
                for i in range(1<<n):
                    if i>>j&1:inner[i]+=inner[i^(1<<j)]
            cut=[inner[-1]-v-inner[~i] for i,v in enumerate(inner)]
        outputs.append((marg,cut,opt))
    assert outputs[0]==outputs[1],(n,k,r,t,a,[p==q for p,q in zip(*outputs)])
    return len(marg)*2,2*C(n,k),len(outputs[0][1] or [])*2

def example():
    # 60 times each weight. Rows = candidate choices, columns = edges.
    S=list(sets(range(14),5))
    E=list(sets(range(14),2))
    inc=np.array([[int(i in e) for i in range(14)] for e in E])
    rows=np.array([[int(i in s and j in s) for i,j in E] for s in S])
    mean=[]
    for h in (5,4):
        weights=[]
        for T in S:
            if sum(i<8 for i in T)!=h:continue
            u=[]
            for i,j in E:
                ix=int(i>=8)+int(j>=8)
                if i in T and j in T:v=([240,0,0] if h==5 else [245,225,0])[ix]
                elif i not in T and j not in T:v=([0,160,84] if h==5 else [0,192,33])[ix]
                else:v=0
                u.append(v)
            weights.append(u)
        W=np.array(weights)
        assert len(W)==(56 if h==5 else 420)
        assert ((W@inc)==60*np.array([16]*8+[15]*6)).all()
        scores=rows@W.T
        assert np.all(scores.max(0)==(2400 if h==5 else 2370))
        mean.append([Q(int(z),60*len(W)) for z in scores.sum(1)])
    bound=[(7*a+6*b)/517 for a,b in zip(*mean)]
    assert max(bound)==Q(159,517)<Q(4,13)
    for s,v in zip(S,bound):
        assert v==Q([240,279,305,318,318,305][sum(i<8 for i in s)],1034)
    print("FINITE14",476*len(S),max(bound),"gap",Q(4,13)-max(bound))

def grid(folder):
    example()
    counts=np.zeros(4,dtype=np.int64)
    def check(*args):counts[:]+=np.array([1,*expand(*args)])
    for n in range(6,14):
        for r in range(2,6):
            for t in range(1,r):
                for k in range(r,7):
                    if n-k-t+1>=k*(r-t):check(n,k,r,t)
                    for a in range(k+t,n-r+1):check(n,k,r,t,a)
    print("EXPANDED",*counts)
    ct=0
    for r in range(2,15):
        for t in range(1,r):
            for k in [r,r+1,2*r,3*r+1]:
                for spare in [0,1,3,7,21]:
                    uniform(k+t-1+k*(r-t)+spare,k,r,t)
                    ct+=1
    print("UNIFORM",ct)
    rows=[]
    for r in range(2,10):
        for t in range(1,r):
            for k in sorted(set([r,max(5,r),r+1,2*r,20,50])):
                for power in (3,4,6,9,12,15,20,30,45,60):
                    n=10**power
                    a=max(k+t,ceil(n*(k/n)**(t/(r+1))))
                    a=min(a,n-r)
                    u,m=upper(n,k,r,t,a)
                    L=lead(n,k,r,t)
                    j=t*(k+1)//r
                    lo=L*Q(C(n,r-t),C(n-j,r-t))
                    assert lo<=u
                    rows.append([n,k,r,t,a,j,float(L),float(lo),float(u),float(u/L),float(m)])
    print("BOUNDS",len(rows))
    p=folder/"bounds26.csv"
    with p.open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow("n k r t a j leading lower upper upper_over_leading max_marginal".split())
        w.writerows(rows)
    return p

if __name__=="__main__":
    path=grid(Path.cwd())
    if "--emit" in sys.argv:
        from emit22 import emit
        emit(path)

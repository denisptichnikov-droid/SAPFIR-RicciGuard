"""An independent check of the flat game, and convergence for the degree game."""
from theory26 import Q,c,C,sets,upper,lead
from pathlib import Path
from math import prod
from scipy.optimize import linprog
import numpy as np
import csv,sys

def lp(A,b,obj):
    sol=linprog(-np.array(obj,float),A_eq=A,b_eq=b,bounds=(0,None),method="highs")
    assert sol.success
    return -sol.fun

def flat(n,k,r,t,dense):
    H=list(range(max(0,r+k-n),r+1))
    A=[[c(h,s) for h in H] for s in range(t+1)]
    b=[C(r,s)*C(k,s)/C(n,s) for s in range(t+1)]
    m=lp(A,b,[h==r for h in H])
    if dense:
        E=list(sets(range(n),r))
        incidence=np.array([[set(D).issubset(e) for e in E] for D in sets(range(n),t)],float)
        optimum=lp(incidence,np.full(len(incidence),C(r,t)/C(n,t)),[max(e)<k for e in E])
        assert abs(m-optimum)<1.e-8
    val=C(k,r)/(m*C(n,r))
    bound=C(k-t,r-t)/C(n-t,r-t)
    assert bound<=val+1.e-8 and val<=1+1.e-8
    if n-k-t+1>=k*(r-t):assert abs(val-bound)<1.e-8
    return val,bound

def asymptotic(n,k,r):
    j=(k+1)//r
    L=lead(n,k,r,1)
    ell=Q(r*j,k)*prod(range(k-j-r+2,k-j+1))
    assert j>=r
    const=(r*float(prod(range(j-r+1,j+1))/ell)/(r-1))**(1/(r+1))
    a=round(const*n**(r/(r+1)))
    assert k+1<=a<=n-r
    u,_=upper(n,k,r,1,a)
    coefficient=(r-1)*(1+1/r)*const
    scaled=float(u/L-1)*n**(1/(r+1))
    return [n,k,r,j,a,scaled,coefficient,scaled/coefficient]

def main():
    rows=[];both=threshold=0
    for n in range(4,22):
        for r in range(2,min(n,7)+1):
            for t in range(1,r):
                for k in sorted({r,min(n,r+1),min(n,r+3),min(n,2*r),n-1,n}):
                    if k<r:continue
                    dense=(n<=10)
                    both+=dense
                    threshold+=n-k-t+1>=k*(r-t)
                    val,bound=flat(n,k,r,t,dense)
                    rows.append([n,k,r,t,int(dense),val,bound])
    print("GAMES",len(rows),both,threshold)
    series=[asymptotic(10**p,k,r) for r in range(2,8)
            for k in sorted({r*r-1,r*r,r*r+r+2,2*r*r,2*r*r-1})
            for p in (6,9,12,16,24,32,48,72,96)]
    err=max(abs(y[-1]-1) for y in series if y[0]==10**96)
    assert err<1.e-8
    print("SERIES",len(series),err)
    for name,keys,table in [("flat26","n k r t full_lp value bound",rows),
                            ("correction26","n k r j a scaled_upper coefficient relative",series)]:
        path=Path(name+".csv")
        with path.open("w",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(keys.split());w.writerows(table)
        if "--emit" in sys.argv:
            from emit22 import emit
            emit(path)
if __name__=="__main__":main()

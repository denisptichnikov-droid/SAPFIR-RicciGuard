"""Additional finite checks of the inclusion, deletion and masking lemmas."""
from fractions import Fraction as Q
from itertools import combinations as sets
from math import comb as C,prod
import numpy as np
from scipy.sparse import csr_matrix
from scipy.linalg import solve
from scipy.optimize import linprog

def c(n,k):return C(n,k) if 0<=k<=n else 0
def response(n,r,t,j):
    return Q((-1)**j*prod(range(r-t,r-t+j)),prod(range(n-r-j+1,n-r+1)))
def direct(n,r,t):
    E=list(sets(range(n),r));T=list(sets(range(n),t))
    ids={u:i for i,u in enumerate(T)}
    idx=np.array([[ids[v] for v in sets(e,t)] for e in E])
    h=np.array([sum(1<<i for i in e) for e in E],dtype=np.int64)
    u=np.array([sum(1<<i for i in e) for e in T],dtype=np.int64)
    x=h[:,None]&u[None,:]
    j=t-sum(((x>>i)&1).astype(np.int8) for i in range(n))
    R=np.array([float(response(n,r,t,q)) for q in range(t+1)])[j]
    A=csr_matrix((np.ones(idx.size),(idx.ravel(),np.repeat(np.arange(len(E)),idx.shape[1]))),
                 shape=(len(T),len(E)))
    D=C(n-t,r-t)
    assert np.abs((A@R)/D-np.eye(len(T))).max()<1.e-10
    return E,T,A,D,R,idx

def check_inverse():
    cases=0
    for r in range(2,13):
        for t in range(1,r):
            for n in list(range(r+t,r+t+10))+[100,10000,10**18]:
                for s in range(t+1):
                    result=sum(C(s,j)*c(n-t-s,r-t-s+j)*response(n,r,t,j) for j in range(s+1))
                    assert result==(s==0)*C(n-t,r-t)
                    cases+=1
    print("INVERSE",cases)

def check_deletion():
    rng=np.random.default_rng(3012)
    count=lp=forced=0;states={}
    for n,r,t,k in [(13,2,1,4),(14,3,1,5),(16,3,2,5),(12,4,2,5),(12,4,3,5),(12,5,3,6)]:
        E,T,A,D,R,I=direct(n,r,t)
        ids={e:i for i,e in enumerate(E)}
        for rep in range(20):
            # small stress examples with random overlapping bans
            deleted=np.zeros(len(E),bool)
            for _ in range(1+rep%max(1,int(.37*D/C(k-t,r-t)))):
                S=sorted(rng.choice(n,size=k,replace=False))
                deleted[[ids[e] for e in sets(S,r)]]=True
            # Also exercise a row with one available edge.
            fixed=None
            active=np.ones(len(T),bool)
            if rep%4==0:
                deleted[:]=False
                fixed=rep
                u=I[fixed,0]
                deleted[A.getrow(u).indices]=True
                active[I[fixed]]=False
                deleted[~active[I].all(1)]=True
                forced+=1
            g=np.flatnonzero(~deleted)
            f=(A@deleted.astype(float))/D
            assert np.all(f[active]<1)
            w=np.zeros(len(E))
            w[g]=(1+(f[I[g]]/(1-f[I[g]])).sum(1))/D
            if fixed is not None:w[fixed]=1
            P=A[active][:,g]
            H=R[g][:,active]/D
            delta=np.linalg.lstsq(P@H,(1.-A@w)[active],rcond=1.e-12)[0]
            w[g]+=H@delta
            ok=bool(np.max(abs(A@w-1))<2.e-8 and w.min()>-2.e-8)
            # Tiny universes deliberately stress the large-n hypotheses.
            sol=linprog(np.zeros(len(g)),A_eq=P,b_eq=np.ones(P.shape[0]),bounds=(0,None),method='highs')
            assert sol.status in [0,2] and (not ok or sol.success)
            if sol.success:assert abs(P@sol.x-1).max()<2.e-7 and min(sol.x)>=-2.e-7
            lp+=sol.success
            key=(n,r,t,k,"forced" if fixed is not None else "random",ok,sol.success)
            states[key]=states.get(key,0)+1
            count+=1
    print("DELETION",count,forced,lp);print("STATES",states)
    assert count==120 and forced==30 and lp==110
    for (n,r,t,k,mode,ok,feasible),num in states.items():
        blocked=mode=="forced" and t>=2 and n-r-t+3 < (r-t+2)*(r-t)
        assert ok==feasible==(not blocked)


def check_mask():
    rng=np.random.default_rng(90)
    count=rows=0
    for a,b,r,t,k in [(6,8,2,1,4),(6,9,3,2,4),(7,10,3,1,5),(6,8,4,2,5),(6,8,4,3,5)]:
        worlds=[]
        base=list(sets(range(a,a+b),r-t))
        for rep in range(9):
            V=sorted(rng.choice(a,size=k,replace=False))
            z={e:1/C(k-t,r-t) for e in sets(V,r)}
            for U in sets(range(a),t):
                if set(U)<=set(V):continue
                allowed=rng.choice(len(base),size=int(rng.integers((len(base)+1)//2,len(base)+1)),replace=False)
                for j in allowed:z[U+base[j]]=1/len(allowed)
            worlds.append(z)
        def marginal(z):
            out={}
            for e,w in z.items():
                for v in sets(e,t):out[v]=out.get(v,0.)+w
            return out
        for ell in reversed(range(t)):
            E,T,A,D,R,I=direct(b,r-ell,t-ell)
            U=list(sets(range(a),ell))
            vals=[]
            for z in worlds:
                old=marginal(z)
                for x in U:
                    vals.append([old.get(x+tuple(i+a for i in v),0.) for v in T])
            baseline=max(np.max(R@np.array(vals).T),0.)+.01
            for z in worlds:
                for x in U:
                    weights=(baseline-R@np.array(vals.pop(0)))/D
                    assert weights.min()>-1.e-10
                    for y,w in zip(E,weights):z[x+tuple(i+a for i in y)]=w
        ref=marginal(worlds[0])
        assert len(ref)==C(a+b,t)
        for z in worlds:
            obs=marginal(z)
            assert all(abs(obs[v]-ref[v])<1.e-8 for v in ref)
            assert abs(sum(z.values())-sum(worlds[0].values()))<1.e-7
            count+=1;rows+=len(obs)
    print("MASK",count,rows)

if __name__=="__main__":
    check_inverse();check_deletion();check_mask()

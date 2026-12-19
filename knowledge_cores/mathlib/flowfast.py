"""Ollivier-Ricci flow for graphs of ~10^4 vertices. Same model as ricciguard.evolve (lazy measure 1/2 on the vertex,
neighbours weighted exp(-l^2), geodesic distance, new length = length * W1/d, floor 1e-12, mean length 1), but
all-pairs Dijkstra in float32 blocks instead of dense Floyd-Warshall, and exact W1 by POT network simplex."""
import numpy as np, ot, time
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
FLOOR=1e-12; EPS=1e-14
def allpairs(n,i,j,l,block=1500):
    G=csr_matrix((l,(i,j)),shape=(n,n)); D=np.empty((n,n),np.float32)
    for s in range(0,n,block): D[s:s+block]=dijkstra(G,directed=False,indices=np.arange(s,min(n,s+block)))
    return D
def step(n,P,l):
    i,j=P.T; D=allpairs(n,i,j,l); w=np.exp(-l**2)
    nb=[[] for _ in range(n)]; nw=[[] for _ in range(n)]
    for a,b,x in zip(i,j,w): nb[a].append(b); nw[a].append(x); nb[b].append(a); nw[b].append(x)
    M=[]
    for v in range(n):
        s=np.array(nb[v]+[v]); m=np.array(nw[v]+[0.]); m=0.5*m/m[:-1].sum(); m[-1]=0.5; M.append(dict(zip(s.tolist(),m.tolist())))
    r=np.empty(len(P))
    for k,(u,v) in enumerate(P):
        keys=sorted(set(M[u])|set(M[v])); diff=np.array([M[u].get(x,0.)-M[v].get(x,0.) for x in keys]); keys=np.array(keys)
        a,b=keys[diff>EPS],keys[diff<-EPS]; sa,sb=diff[diff>EPS],-diff[diff<-EPS]; sb*=sa.sum()/sb.sum()
        W=ot.emd2(sa,sb,D[np.ix_(a,b)].astype(np.float64),numItermax=10**7) if len(a)>1 and len(b)>1 else float(D[np.ix_(a,b)].astype(np.float64).ravel()@(sb if len(a)==1 else sa))
        r[k]=W/D[u,v]
    return r
def evolve(n,und,steps,log=None):
    P=np.array(und); assert connected_components(csr_matrix((np.ones(len(P)),tuple(P.T)),shape=(n,n)),directed=False)[0]==1
    l=np.ones(len(P)); kap0=None
    for t in range(steps):
        t0=time.time(); r=step(n,P,l)
        if kap0 is None: kap0=1-r
        l=np.maximum(l*r,FLOOR); l=l/l.mean()
        if log: print("step",t+1,"sec",round(time.time()-t0),"len min/max",l.min(),l.max(),flush=True)
    return kap0,l

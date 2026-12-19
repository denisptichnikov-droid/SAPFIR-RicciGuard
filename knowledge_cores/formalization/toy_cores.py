"""Toy check: cores = balls in the flowed metric, heat maps, W1 between maps. No external data."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home()/"ricciguard/wt_transfer"))
import itertools, numpy as np, networkx as nx
import ricciguard as rg
from scipy.optimize import linprog
# cliques: A={0,1,2,3} B={3,4,5,6} share 3; C={7,8,9,10} D={10,11,12,13} share 10; bridge 6-7
CL = [(0,1,2,3),(3,4,5,6),(7,8,9,10),(10,11,12,13)]
G = nx.Graph(); [G.add_edges_from(itertools.combinations(q,2)) for q in CL]; G.add_edge(6,7)
n = len(G); mu = np.ones(n); LAM = 1.
def w1(a,b,d):
    c=d.ravel(); A=[]
    for i in range(n): m=np.zeros((n,n)); m[i]=1; A.append(m.ravel())
    for j in range(n): m=np.zeros((n,n)); m[:,j]=1; A.append(m.ravel())
    r=linprog(c,A_eq=np.array(A),b_eq=np.r_[a,b],method="highs"); assert r.status==0; return r.fun
def run(length, r, m, show=True):
    H=nx.Graph(); H.add_weighted_edges_from((u,v,l) for (u,v),l in length.items())
    d=nx.floyd_warshall_numpy(H,nodelist=range(n),weight="weight")
    mass=np.array([mu[d[x]<=r+1e-9].sum() for x in range(n)])
    centres=[]
    for x in sorted(range(n),key=lambda x:(-mass[x],x)):
        if mass[x]>=m and all(d[x,c]>r+1e-9 for c in centres): centres.append(x)
    cores=[np.flatnonzero(d[c]<=r+1e-9).tolist() for c in centres]
    W=np.zeros((n,n))
    for (u,v),l in length.items(): W[u,v]=W[v,u]=np.exp(-l*l)
    maps=[]
    for K in cores:
        A=np.diag(W.sum(1)+LAM/mu)-W; b=np.zeros(n)
        for x in K: A[x]=0; A[x,x]=1; b[x]=1
        maps.append(np.linalg.solve(A,b))
    if show:
        for c,K,h in zip(centres,cores,maps): print(" centre",c,"core",K,"h",np.round(h,3))
        D=np.array([[w1(a/a.sum(),b/b.sum(),d) for b in maps] for a in maps]); print(np.round(D,2))
    return len(cores)
for steps in (0,1,2,3,5,10):
    L={tuple(sorted(e)):1. for e in G.edges} if steps==0 else rg.evolve(G,steps)[1]
    print("STEPS",steps,{e:round(L[e],3) for e in [(0,1),(0,3),(3,4),(4,5),(3,6),(5,6),(6,7)]})
    for r in sorted({round(x,2) for x in (.3,.6,.8,1.,1.2,1.5,2.)}): 
        print(" r",r,"cores",run(L,r,3,False),end=";")
    print()
print("==== details")
for steps,r in ((1,1.24),(1,1.0),(2,1.0),(2,1.6),(5,1.0),(10,1.0)):
    L=rg.evolve(G,steps)[1]; print("steps",steps,"r",r); run(L,r,3)
print("==== N(r), steps 2")
L=rg.evolve(G,2)[1]; print([(round(x,2),run(L,x,3,False)) for x in np.arange(.1,9,.1)])
print("==== N(r), steps 1")
L=rg.evolve(G,1)[1]; print([(round(x,2),run(L,x,3,False)) for x in np.arange(.1,9,.1)])

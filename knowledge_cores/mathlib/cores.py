"""Geometric core K_j versus logical core F_j on Mathlib sections.
usage: cores.py sizes | run     (sizes prints no overlap statistic)"""
import sys, pickle, pathlib, json, time
sys.path.insert(0, str(pathlib.Path.home()/"ricciguard/wt_transfer"))
import numpy as np, networkx as nx, ricciguard as rg
from scipy.sparse.csgraph import dijkstra
from scipy.sparse import csr_matrix
H=pathlib.Path(__file__).resolve().parent; D=H/"data"; O=H/"out"; O.mkdir(exist_ok=True)
EPS=1e-9

def section(prefix):
    """Explicit support arrows inside one section; cycles glued; largest component. x->y: x uses y."""
    meta,E=pickle.load(open(D/"explicit.pkl","rb"))
    ins=lambda n:(meta[n][0]+".").startswith(prefix+".")
    g=nx.DiGraph(sorted((a,b) for a,b in E if ins(a) and ins(b)))
    g=g.subgraph(sorted(max(nx.weakly_connected_components(g),key=len)))
    scc=[sorted(c) for c in nx.strongly_connected_components(g)]; scc.sort()
    of={x:i for i,c in enumerate(scc) for x in c}
    A=sorted({(of[a],of[b]) for a,b in g.edges if of[a]!=of[b]})
    return [c[0] for c in scc], A, sum(len(c)>1 for c in scc)

def lengths(n,A,steps):
    und=sorted({(min(e),max(e)) for e in A})
    if steps==0: return {e:1. for e in und}
    f=D/f"flow_{n}_{len(und)}_{steps}.json"
    if f.exists(): return {(int(a),int(b)):l for a,b,l in json.load(open(f))}
    G=nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(und)
    L=rg.evolve(G,steps)[1]; L={(int(a),int(b)):float(l) for (a,b),l in L.items()}
    json.dump([[a,b,l] for (a,b),l in L.items()],open(f,"w")); return L

def metric(n,L):
    i,j=np.array(list(L)).T; l=np.array(list(L.values()))
    return dijkstra(csr_matrix((l,(i,j)),shape=(n,n)),directed=False)

def radius(d,target):
    """Radius at which the mean ball mass is closest to target."""
    v=np.sort(d.ravel()); return float(v[int(round(target*len(d)))-1])

def centres(d,r,m):
    mass=(d<=r+EPS).sum(1); C=[]
    for x in sorted(range(len(d)),key=lambda x:(-mass[x],x)):
        if mass[x]<m: break
        if all(d[x,c]>r+EPS for c in C): C.append(x)
    return C

def heat(n,L,K,lam):
    W=np.zeros((n,n))
    for (u,v),l in L.items(): W[u,v]=W[v,u]=np.exp(-l*l)
    B=np.diag(W.sum(1)+lam)-W; out=[]
    for k in K:
        o=~k; h=np.ones(n); h[o]=np.linalg.solve(B[np.ix_(o,o)],W[np.ix_(o,k)].sum(1)); out.append(h)
    return np.array(out)

def build(n,A,steps,target,m,lam,theta):
    L=lengths(n,A,steps); d=metric(n,L); r=radius(d,target) if steps else 1.
    c=centres(d,r,m); K=[d[x]<=r+EPS for x in c]; h=heat(n,L,K,lam)
    return dict(d=d,r=r,c=c,K=np.array(K),C=h>=theta-EPS)

SECTIONS=["Mathlib.Geometry.Euclidean","Mathlib.Combinatorics.Matroid","Mathlib.SetTheory.Ordinal"]
if __name__=="__main__" and sys.argv[1]=="sizes":
    for s in SECTIONS:
        names,A,cyc=section(s); n=len(names); t=time.time()
        deg=np.bincount(np.array(A).ravel(),minlength=n)
        print("##",s,"n",n,"arrows",len(A),"glued cycles",cyc,"max deg",deg.max())
        tgt=1+2*len({(min(e),max(e)) for e in A})/n
        for st in (0,2):
            for lam in (.1,.3,1.):
                b=build(n,A,st,tgt,10,lam,.3)
                k=b["K"].sum(1)
                L=lengths(n,A,st); h=heat(n,L,b["K"],lam)
                print(" steps",st,"r %.3f"%b["r"],"cores",len(k),"|K| med",np.median(k),"max",k.max(),"lam",lam,
                  {th:(int(np.median((h>=th).sum(1))),int((h>=th).sum(1).max())) for th in (.1,.2,.3,.5)},"covered K",b["K"].any(0).sum(),flush=True)
        print(" sec",round(time.time()-t))
        print(" sample",names[::max(1,n//12)])

"""Discrete multi-step Ollivier curvature on the fixed unit graph.

Score for an edge is W1 = 1 - kappa (larger is cut earlier). No Ricci flow
updates. Exact unregularised LP to floating-point tolerance on the 2-core.
"""
from collections import deque
import networkx as nx
import numpy as np
from scipy.optimize._highspy._core import _Highs, HighsModelStatus
from ricciguard import unit_graph

TIMES = (1,4,8,16,24)
NAMES = tuple(f"t{t}" for t in TIMES)+("nonlazy8",)


class Lipschitz:
    """Kantorovich dual. Fix f_0=0, |f_u-f_v|<=1 on graph edges.

    All optimal vertices have integral potentials by total unimodularity.
    Retain the basis across different objectives and check feasibility.
    """
    def __init__(self,n,edges):
        model = self.model = _Highs()
        for key,value in (("output_flag",False),("solver","simplex"),
                         ("simplex_strategy",4),("presolve","off"),("dual_feasibility_tolerance",1e-8)):
            model.setOptionValue(key,value)
        self.cols = np.arange(n,dtype=np.int32)
        bounds = np.full(n,float(n))
        bounds[0]=0
        model.addCols(n,np.zeros(n),-bounds,bounds,0,[],[],[])
        m = len(edges)
        self.edges = np.asarray(edges,dtype=np.int32)
        model.addRows(m,-np.ones(m),np.ones(m),2*m,np.arange(0,2*m,2,dtype=np.int32),
                      self.edges.ravel(),np.tile([1.,-1.],m))

    def solve(self, diff):
        m = self.model
        a = float(np.max(np.abs(diff)))
        if a<1.e-17:
            return 0.
        scale=1.e5/a
        m.changeColsCost(len(diff),self.cols,-diff*scale)
        m.run()
        if m.getModelStatus()!=HighsModelStatus.kOptimal:
            m.setBasis()
            m.run()
            if m.getModelStatus()!=HighsModelStatus.kOptimal:
                raise ArithmeticError(str(m.getModelStatus()))
        f = np.rint(m.getSolution().col_value)
        x,y = self.edges.T
        assert np.max(np.abs(f[x]-f[y]))<=1
        val = float(diff@f)
        assert abs(val + m.getObjectiveValue()/scale) < 1.e-9
        return val


def component(h, times=TIMES, *, nonlazy=True):
    nodes=sorted(h)
    n=len(nodes)
    pos={v:i for i,v in enumerate(nodes)}
    keys=sorted((min(u,v),max(u,v)) for u,v in h.edges)
    pairs=np.array([(pos[u],pos[v]) for u,v in keys])
    a,b=pairs.T
    adj=[set() for _ in nodes]
    for i,j in pairs:
        adj[i].add(j)
        adj[j].add(i)
    p=nx.to_scipy_sparse_array(h,nodelist=nodes,weight=None,dtype=float,format="csr")
    p=p.multiply(1./np.asarray(p.sum(axis=1)).reshape(-1,1)).tocsr()
    queue=deque(i for i,row in enumerate(adj) if len(row)==1)
    peel=[]
    while queue:
        i=queue.popleft()
        if not adj[i]:
            continue
        j=adj[i].pop()
        adj[j].remove(i)
        peel.append((i,j))
        if len(adj[j])==1:
            queue.append(j)
    core=[i for i in range(n) if adj[i]]
    idx={v:i for i,v in enumerate(core)}
    if core:
        solver=Lipschitz(len(core),[(idx[i],idx[j]) for i in core for j in sorted(adj[i]) if j>i])

    def cost(mat):
        # Every unit of net imbalance at a pendant vertex has to pass its
        # only edge. Move it to the parent and keep the exact cost.
        diff=mat[a]-mat[b]
        result=np.zeros(len(diff))
        for i,j in peel:
            result+=np.abs(diff[:,i])
            diff[:,j]+=diff[:,i]
        if core:
            result+=np.array([solver.solve(row) for row in diff[:,core].copy(order="C")])
        return dict(zip(keys,result.tolist()))

    lazy=simple=np.eye(n)
    out={}
    for step in range(1, max((*times, 8 if nonlazy else 0)) + 1):
        lazy=(lazy+p@lazy)*.5
        if nonlazy and step<=8:
            simple=p@simple
        if step in times:
            out["t"+str(step)]=cost(lazy)
        if nonlazy and step==8:
            out["nonlazy8"]=cost(simple)
    return out


def multiscale(g):
    g=unit_graph(g)
    out={m:{} for m in NAMES}
    for nodes in nx.connected_components(g):
        if len(nodes)==1:
            continue
        if len(nodes)==2:
            e=tuple(sorted(nodes))
            for key in out:
                out[key][e]=float(key=="nonlazy8")
            continue
        for key,score in component(g.subgraph(nodes)).items():
            out[key].update(score)
    return out

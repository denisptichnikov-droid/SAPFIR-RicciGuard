"""Exact bridge decomposition for the lazy Ricci flow in ricciguard.py.

On a bridge uv residual u-side mass can reach the v-side only through uv.
Move each off-edge neighbor's mass to its endpoint, then cross uv with
1 - mu_u(v) - mu_v(u). Distances from a neighbor to an endpoint may be
shorter than the edge length when the neighbor is connected by a cycle.
For a non-bridge pair, each incident bridge supports a disjoint branch.
Collapse each such neighbor to its endpoint, add the mandatory travel cost,
and solve the original transport inside the remaining (non-bridge) graph.
Removing bridges cannot shorten or lengthen any path within these blocks.
"""
import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import floyd_warshall

from ricciguard import EPS, FLOOR, transport, unit_graph


def _step(size, edges, length, bridge, core, cyclic):
    i,j = edges.T
    w = np.exp(-length**2)
    normalizer = np.bincount(i,w,minlength=size) + np.bincount(j,w,minlength=size)
    if normalizer.min() == 0:
        raise ArithmeticError("neighbor weights underflow")
    scale = .5/normalizer
    a,b = w*scale[i],w*scale[j]
    d = length.copy()
    if len(cyclic):
        x,y = core
        adjacency = csr_matrix((length[cyclic],(x,y)),shape=(1+int(core.max()),)*2)
        cost = floyd_warshall(adjacency, directed=False)
        d[cyclic] = cost[x,y]
    travel = np.bincount(i,a*d,minlength=size) + np.bincount(j,b*d,minlength=size)
    ratio = (travel[i]-a*d + travel[j]-b*d)/d + (1.-a-b)
    if len(cyclic):
        fixed = d*bridge
        base = np.bincount(i,a*fixed,minlength=size) + np.bincount(j,b*fixed,minlength=size)
        # Half of each measure already sits on its center. Add the entire
        # collapsed neighbor mass there, keeping all other masses unchanged.
        measures = np.zeros_like(cost)
        measures[x,y],measures[y,x] = a[cyclic],b[cyclic]
        np.fill_diagonal(measures,1.-measures.sum(axis=1))
        for idx,u,v in zip(cyclic,x,y):
            diff = measures[u]-measures[v]
            src,dst = np.flatnonzero(diff>EPS),np.flatnonzero(diff < -EPS)
            pay = transport(diff[src].tolist(), (-diff[dst]).tolist(),
                            cost[src[:,None],dst].tolist())
            ratio[idx] = (base[i[idx]]+base[j[idx]]+pay)/d[idx]
    return ratio


def evolve(g,steps=10,history=False):
    """Same return signature as ricciguard.evolve, modulo roundoff."""
    if not isinstance(steps,int) or steps < 1:
        raise ValueError("steps must be positive")
    g = unit_graph(g)
    bridges = {tuple(sorted(e)) for e in nx.bridges(g)}
    initial,final,trace = {},{},[]
    diag = dict(floors=0,pairs=0,isolates=0)
    for component in nx.connected_components(g):
        vertices = sorted(component)
        if len(vertices)==1:
            diag["isolates"]+=1
            continue
        if len(vertices)==2:
            edge = tuple(vertices)
            diag["pairs"]+=1
            initial[edge]=final[edge]=1.
            if history:
                trace.extend((t,edge,1.,1.) for t in range(1,steps+1))
            continue
        lookup = {v:i for i,v in enumerate(vertices)}
        keys = sorted((min(u,v),max(u,v)) for u,v in g.subgraph(vertices).edges)
        pairs = np.array([(lookup[u],lookup[v]) for u,v in keys])
        mask = np.array([e in bridges for e in keys])
        cyclic = np.flatnonzero(~mask)
        core = np.unique(pairs[cyclic].ravel(),return_inverse=True)[1].reshape(-1,2).T
        length = np.ones(len(keys))
        for t in range(1,steps+1):
            ratio = _step(len(vertices),pairs,length,mask,core,cyclic)
            if t==1:
                initial.update(zip(keys,(1.-ratio).tolist()))
            updated = length*ratio
            diag["floors"]+=int(np.sum(updated<FLOOR))
            updated = np.maximum(updated,FLOOR)
            length = updated/updated.mean()
            if not np.all(np.isfinite(length)):
                raise ArithmeticError("nonfinite length")
            if history:
                trace.extend((t,e,float(1.-r),float(z)) for e,r,z in zip(keys,ratio,length))
        final.update(zip(keys,length.tolist()))
    return initial,final,diag,trace

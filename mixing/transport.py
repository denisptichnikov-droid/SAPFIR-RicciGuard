"""Compute W1 and TV only on observed paths with a common midpoint."""
import hashlib
import json
import sys

import networkx as nx
import numpy as np

from expansion import cases as c
from mixing.inputs import ALL, CACHE, load
from mixing.rules import TIMES
from sensitivity.queries.extra import subset, wanted


def measures(g, needed):
    key = [sorted(c.pair(*e) for e in g.edges),needed,TIMES,"lazy-dual-v1"]
    fingerprint = hashlib.sha256(json.dumps(key).encode()).hexdigest()
    dest = CACHE/"costs"/(fingerprint+".json")
    if not dest.exists():
        w1 = subset(g,needed,TIMES)
        nodes = sorted(g)
        pos = {v:i for i,v in enumerate(nodes)}
        a = nx.to_scipy_sparse_array(g,nodelist=nodes,dtype=float,weight=None,format="csr")
        prob = a.multiply(1/np.asarray(a.sum(axis=1)).reshape(-1,1)).tocsr()
        mat = np.eye(len(g))
        vals = []
        for t in range(1,max(TIMES)+1):
            mat = (mat + prob @ mat)/2
            if t not in TIMES:
                continue
            tv = [round(float(np.abs(mat[pos[u]]-mat[pos[v]]).sum())/2,12) for u,v in needed]
            vals.append([[w1[t][e] for e in needed],tv])
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(json.dumps(vals))
    payload = json.loads(dest.read_text())
    return {(metric,t):dict(zip(needed,values,strict=True))
            for t,row in zip(TIMES,payload,strict=True)
            for metric,values in zip(("w1","tv"),row,strict=True)}


def prime(panel):
    f,q = load(panel)
    for seed in c.SEEDS:
        edits = c.batches(f,q,seed)["second"]
        assert len(edits)==12
        obs = f+list(edits.values())
        measures(c.graph(obs),wanted(q,c.index(obs)))
    print(panel,"cached",flush=True)


if __name__=="__main__":
    offset,stride = map(int,sys.argv[1:] or ("0","1"))
    for name in ALL[offset::stride]:
        prime(name)

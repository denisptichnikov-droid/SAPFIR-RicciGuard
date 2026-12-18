"""Cache unlabelled scores by topology. Only request edges on competing paths."""
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import networkx as nx
from expansion import cases as c
from hybrids import geometry
from hybrids.panels import ALL,SEEDS,load

CACHE = c.ROOT/"build"/"hybrids"/"prices"


def needed(queries,ix):
    result = set()
    for key in queries:
        ps = c.paths(ix,key)
        if len({z for w,z in ps})>1 and len({w for w,z in ps})==1:
            for w,z in ps:
                result.update((c.pair(key[0],w),c.pair(w,z)))
    return sorted(result)


def prices(obs,qs):
    req = needed(qs,c.index(obs))
    if not req:
        return {}
    g = c.graph(obs)
    code = Path(geometry.__file__).read_bytes()
    spec = [sorted(c.pair(x,y) for x,y in g.edges),req]
    name = hashlib.sha256(code+json.dumps(spec).encode()).hexdigest()
    f = CACHE/(name+".json")
    if not f.exists():
        values = geometry.edge_scores(g,req)
        values["betweenness"] = {c.pair(*e):round(v,12)
                                  for e,v in nx.edge_betweenness_centrality(g).items()}
        values["jaccard"] = {(x,y):round(1-v,12) for x,y,v in nx.jaccard_coefficient(g,req)}
        f.parent.mkdir(parents=True,exist_ok=True)
        f.write_text(json.dumps({m:[row[e] for e in req] for m,row in values.items()},
                                allow_nan=False))
    return {m:dict(zip(req,row,strict=True)) for m,row in json.loads(f.read_text()).items()}


def prime(key):
    name,seed = key
    facts,qs=load(name)
    batch = c.batches(facts,qs,seed)
    for book in batch.values():
        assert len(book)==12
        prices(facts+list(book.values()),qs)
    return key


if __name__=="__main__":
    jobs = [(p,s) for p in ALL for s in SEEDS]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 2) as pool:
        for i,key in enumerate(pool.map(prime,jobs),1):
            if i%8==0:
                print(i,key,flush=True)

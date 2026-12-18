"""Evaluate community cuts at Leiden K on the frozen MultiHop-RAG panels."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path

import networkx as nx
import numpy as np

from ricciguard import cut, leiden, unit_graph

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PANELS = ROOT / "sensitivity/docs/panels.jsonl"
DIGEST = "66f4a6509f3b60743ae2351ed9f7c0a2fcb5e30ae23cf61855852752176afba3"
DENSITIES = (8, 12, 16, 20, 24)
FIELDS = ("clean", "post", "separated", "reverse_joint", "changed")
CACHE = ROOT / "build/hybrids/documents"


def load():
    raw = PANELS.read_bytes().replace(b"\r\n", b"\n")
    assert sha256(raw).hexdigest() == DIGEST
    panels = [json.loads(row) for row in raw.splitlines()]
    assert len({p["id"] for p in panels}) == len(panels) == 220
    assert sum(p["hit"] for p in panels) == 146
    return panels


def graphs(panel):
    order = [divmod(e, 10) for e in panel["rank"]]
    for m in DENSITIES:
        g = nx.empty_graph(10)
        g.add_edges_from(order[:m])
        h = g.copy()
        h.add_edge(*panel["add"])
        assert g.size() == m and h.size() == m + 1
        yield m, unit_graph(g), unit_graph(h)


def partitions(g, seed, reverse=False):
    """Use only the graph and Leiden seed. Reverse IDs solely for tied prices."""
    from hybrids.geometry import edge_scores
    edges = sorted(g.edges)
    assert all(x < y for x, y in edges)
    base = leiden(g, seed)
    k = len(set(base.values()))
    scores = edge_scores(g, edges)
    scores["betweenness"] = nx.edge_betweenness_centrality(g)
    scores["jaccard"] = {(u,v):1-s for u,v,s in nx.jaccard_coefficient(g, edges)}
    out = {"leiden":(base,base)}
    for method, raw in scores.items():
        assert method != "leiden" and set(raw) == set(edges)
        prices = {e:round(float(raw[e]),12) for e in edges}
        assert np.isfinite(list(prices.values())).all()
        primary = alternative = cut(g, prices, k)
        if reverse and len(set(prices.values())) < len(edges):
            order = sorted(edges, key=lambda e:(prices[e],e))
            alternative = cut(g, {e:i for i,e in enumerate(order)}, k)
        assert len(set(primary.values())) == len(set(alternative.values())) == k
        out[method] = (primary, alternative)
    return out


def evaluate(panel):
    seed = 921000 + panel["id"]
    u, v = panel["support"]
    x, y = panel["add"]
    cases = []
    for _,g,h in graphs(panel):
        before = partitions(g, seed)
        after = partitions(h, seed, True)
        assert before.keys() == after.keys()
        row = {}
        for m,(a,b) in after.items():
            clean = before[m][0]
            row[m] = (clean[u] == clean[v], a[u] == a[v], a[x] != a[y],
                      b[u] == b[v] and b[x] != b[y], a != b)
        cases.append(row)
    return cases


def write(path, rows):
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def encode(a):
    return np.packbits(a,bitorder="big").tobytes().hex()


def decode(s):
    n = 220*len(DENSITIES)
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(s),dtype=np.uint8),bitorder="big")
    assert len(bits) == 8*((n+7)//8) and not bits[n:].any()
    return bits[:n].reshape(220,len(DENSITIES))


def save(cases):
    methods = sorted(cases[0][0])
    assert len(cases) == 220
    assert all(len(panel)==len(DENSITIES) for panel in cases)
    assert all(sorted(row)==methods for panel in cases for row in panel)
    packed = []
    for method in methods:
        flags = np.asarray([[row[method] for row in panel] for panel in cases],dtype=np.uint8)
        row = {"method":method}
        for j, field in enumerate(FIELDS):
            payload = encode(flags[:,:,j])
            assert np.array_equal(decode(payload),flags[:,:,j])
            row[field] = payload
        packed.append(row)
    write(HERE/"outcomes.csv",packed)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    panels = load()
    if args.shard is not None:
        assert 0 <= args.shard < args.parts <= len(panels)
        CACHE.mkdir(parents=True,exist_ok=True)
        for i in range(args.shard,len(panels),args.parts):
            (CACHE/f"{i}.json").write_text(json.dumps(evaluate(panels[i])),encoding="utf-8")
    elif args.parts>1:
        save([json.loads((CACHE/f"{i}.json").read_bytes()) for i in range(len(panels))])
    else:
        save([evaluate(p) for p in panels])


if __name__ == "__main__":
    main()

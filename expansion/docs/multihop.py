"""MultiHop-RAG, a separate support co-location experiment for news articles."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import urllib.request

import networkx as nx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import hotpot_filter as hf
import hotpot_surgery as hs
import multi_summary as ms
import ricciguard as rg
from multiscale import multiscale
from scale_choice import choose_time
from scale_benchmark import write_csv

CACHE = ROOT / "build/expansion/docs"
OUT = Path(__file__).resolve().parent
REF = "b6110b303257e3e1431fad05d4724d91c4a23e7d"
BASE = f"https://raw.githubusercontent.com/yixuantt/MultiHop-RAG/{REF}/dataset/"
SHA = {"MultiHopRAG.json": "fcb9efe65c7730dd4126a42afb6c2c7e45721ebb",
       "corpus.json": "bb98345ef3921312aad05fd117b5a3e39888de2c"}
DIGEST = "2bf6b1f4efa6abfe44766ef19bc010f62aaf42ba58d54a5c626ad97821e33e5e"
GRAPH_SHA = "22aab6a9b833ba341aedfdbb16c0b3643a94e92b29e27656e55d2036df394a69"


def read_source(name):
    path = CACHE / name
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(BASE + name, timeout=100) as response:
            data = response.read()
    git_hash = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if git_hash != SHA[name]:
        raise ValueError(f"{name} has unexpected git blob hash {git_hash}")
    return json.loads(data)


def tokens(text):
    return [s.lower() for s in re.findall("[A-Za-z0-9]+", text)]


def project(questions, docs):
    urls = {row["url"]: i for i, row in enumerate(docs)}
    if len(urls) != len(docs):
        raise ValueError("duplicate URL")
    queries = []
    for i, q in enumerate(questions):
        pos = list(dict.fromkeys(urls[e["url"]] for e in q["evidence_list"]))
        if len(pos) == 2:
            queries.append([i, q["question_type"], " ".join(tokens(q["query"])), pos])
    corpus = [" ".join(tokens(d["title"] + " " + d["body"])[:240]) for d in docs]
    return json.dumps([queries, corpus], separators=(",", ":")).encode()


def source():
    CACHE.mkdir(parents=True, exist_ok=True)
    file = CACHE / "tokens.json"
    data = file.read_bytes() if file.exists() else project(*map(read_source, SHA))
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("projection digest mismatch")
    if not file.exists():
        file.write_bytes(data)
    return json.loads(data)


def select(questions):
    seen = set()
    for q in sorted(questions, key=lambda x: hashlib.sha256(f"mr:{x[0]}".encode()).digest()):
        if not seen.intersection(q[3]):
            seen.update(q[3])
            yield q


def vectorizer(corpus):
    df = Counter(term for doc in corpus for term in set(doc.split()))
    idf = {term: math.log((len(corpus)+1)/(freq+1))+1 for term, freq in df.items()}

    def vector(text):
        weights = {t: (1 + math.log(n))*idf[t] for t, n in Counter(text.split()).items()
                   if t in idf and len(t) > 1}
        norm = math.sqrt(math.fsum(x*x for x in weights.values()))
        return {key: v/norm for key, v in weights.items()}

    return vector


def similarity(a, b):
    return round(math.fsum(v*b.get(t, 0.) for t, v in a.items()), 12)


def build(questions, corpus):
    vector = vectorizer(corpus)
    docs = [vector(doc) for doc in corpus]
    for i, kind, query, pos in select(questions):
        q = vector(query)
        rank = sorted(range(len(docs)), key=lambda d: (-similarity(q, docs[d]), d))
        nodes = sorted(pos + [d for d in rank if d not in pos][:8])
        panel = dict(id=i, kind=kind, nodes=nodes, positive=[nodes.index(d) for d in pos])
        neighbors = [[j for j in sorted(range(len(nodes)), key=lambda j:
                      (-similarity(docs[d], docs[nodes[j]]), nodes[j])) if u != j]
                     for u, d in enumerate(nodes)]
        for k, field in hs.FIELDS.items():
            panel[field] = sorted({tuple(sorted((u, v))) for u, row in enumerate(neighbors)
                                   for v in row[:k]})
        yield panel


FAMILIES = ("flow", "t16", "adaptive", "jaccard", "betweenness")


def methods(g, seed):
    base = rg.leiden(g, seed)
    k = len(set(base.values()))
    yield "leiden", base, [], ""
    scales = multiscale(g)
    t = choose_time(g)
    jaccard = {(u, v): 1-s for u, v, s in nx.jaccard_coefficient(g, g.edges)}
    scores = (rg.evolve(g, steps=10)[1], scales["t16"], scales[f"t{t}"],
              jaccard, nx.edge_betweenness_centrality(g))
    for name, score in zip(FAMILIES, scores, strict=True):
        filtered, direct, dropped = hf.partition(g, score, seed)
        time = t if name == "adaptive" else (16 if name == "t16" else "")
        yield name + "_filter", filtered, dropped, time
        yield name + "_cut", direct, [], time
        yield name + "_fixed", rg.cut(g, score, k), [], time


def evaluate(panels):
    for i, d in enumerate(panels):
        graphs, (u, v), edge = hs.prepare(d, i)
        if edge is None:
            continue
        x, y = edge
        seed = 8000 + i
        for knn, g in graphs.items():
            h = g.copy()
            h.add_edge(x, y)
            for left, right in zip(methods(g, seed), methods(rg.unit_graph(h), seed), strict=True):
                method, a, drop0, t0 = left
                other, b, drop1, t1 = right
                assert method == other
                post, separated = int(b[u] == b[v]), int(b[x] != b[y])
                yield dict(id=d["id"], kind=d["kind"], seed=seed, knn=knn, method=method,
                           edges=g.number_of_edges(), drop0=len(drop0), drop1=len(drop1),
                           flagged=int(tuple(sorted(edge)) in drop1), k0=len(set(a.values())),
                           k1=len(set(b.values())), t0=t0, t1=t1, clean=int(a[u] == a[v]),
                           post=post, separated=separated, joint=post*separated)


def summarize(rows):
    ids = sorted({r["id"] for r in rows})
    table = {(r["knn"], r["method"], r["id"]): r for r in rows}
    expected = len(ids)*len(hs.FIELDS)*(1+3*len(FAMILIES))
    if not ids or len(table) != expected or len(rows) != expected:
        raise ValueError("unmatched question panels")
    pairs = [(m + suffix, "leiden") for m in FAMILIES for suffix in ("_filter", "_fixed")]
    pairs += [(m + "_filter", m + "_cut") for m in FAMILIES]
    pairs += [("adaptive_filter", m + "_filter") for m in FAMILIES if m != "adaptive"]
    w = ms.boot(len(ids))
    for knn in hs.FIELDS:
        for method, ref in pairs:
            a, b = ([table[knn, m, i] for i in ids] for m in (method, ref))
            if ref.endswith("_cut") or method.endswith("_fixed"):
                assert all(x["k0"] == y["k0"] and x["k1"] == y["k1"] for x, y in zip(a,b))
            for metric in hs.METRICS:
                x = [r[metric] for r in a]
                y = [r[metric] for r in b]
                result = ms.calc(x, y, w)
                wins = sum(u > v for u, v in zip(x, y))
                losses = sum(u < v for u, v in zip(x, y))
                n = wins + losses
                tail = sum(math.comb(n, j) for j in range(min(wins, losses) + 1))
                p = min(1., 2 * tail / 2**n)
                yield dict(knn=knn, method=method, reference=ref, metric=metric,
                           questions=len(ids), count=sum(x), ref_count=sum(y),
                           wins=wins, losses=losses, mcnemar_p=f"{p:.10g}",
                           **{name: f"{result[key]:.6f}" for name, key in [
                               ("pct", "value"), ("ref_pct", "reference_value"),
                               ("delta_pp", "delta"), ("lo_pp", "lo"), ("hi_pp", "hi")]})


def load_panels(rebuild=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    if rebuild:
        contents = "".join(json.dumps(p, separators=(",", ":"))+"\n"
                           for p in build(*source()))
        (CACHE / "graphs.jsonl").write_text(contents, encoding="utf-8", newline="\n")
    else:
        contents = (OUT / "graphs.jsonl").read_text(encoding="utf-8")
    if hashlib.sha256(contents.encode()).hexdigest() != GRAPH_SHA:
        raise ValueError("graph digest mismatch")
    panels = [json.loads(line) for line in contents.splitlines()]
    assert len(panels) == len({p["id"] for p in panels}) == 220
    assert len({p["nodes"][i] for p in panels for i in p["positive"]}) == 440
    for i, d in enumerate(panels):
        assert len(set(d["nodes"])) == 10
        graphs, pos, edge = hs.prepare(d, i)
        assert graphs[1].edges <= graphs[2].edges <= graphs[3].edges
        if edge:
            assert len(set(pos).intersection(edge)) == 1
            assert not any(g.has_edge(*edge) for g in graphs.values())
    return panels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="recreate graphs from original sources")
    parser.add_argument("--check", action="store_true", help="check inputs without running partitions")
    args = parser.parse_args()
    panels = load_panels(args.rebuild)
    print("Selected", len(panels), Counter(p["kind"] for p in panels), flush=True)
    if args.check:
        sys.exit(0)
    rows = list(evaluate(panels))
    summary = list(summarize(rows))
    write_csv(CACHE / "runs.csv", rows)
    write_csv(OUT / "summary.csv", summary)
    print("Evaluated", summary[0]["questions"], "questions")

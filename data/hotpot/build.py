"""Build HotpotQA document graphs from anonymous counts, offline.

python data/hotpot/build.py
python data/hotpot/build.py --check
python data/hotpot/build.py --verify-sources  # optional, network + datasets
"""
from collections import Counter
import argparse
import html
import itertools
import json
from math import fsum, log, sqrt
from pathlib import Path
import random
import re
import unicodedata

HERE = Path(__file__).resolve().parent
LIMIT = 192
STOP = set("about after all along also among and are around based been before being between born both but called can during each first five for four from had has have her him his into its known later like made may more most not now one only originally other our out over same several she since some such than that the their them then there these they this those three through two under until upon used very was well were when where which while who whose will with would".split())
QA = "hotpotqa/hotpot_qa"
DOCS = "underfrog/hotpotqa-distractor-docs-validation"


def read_rows(name):
    return [json.loads(x) for x in (HERE/name).read_text(encoding="utf-8").splitlines()]


def clean(s):
    return unicodedata.normalize("NFC", " ".join(html.unescape(s).split()))


def anonymize(texts):
    """No titles, questions, supporting annotations or global vocabulary."""
    counts = []
    for doc in texts:
        text = re.sub(r"[\u0300-\u036f]", "", unicodedata.normalize("NFKD", doc)).lower()
        counts.append(Counter(t for t in re.findall("[a-z0-9]{3,}", text) if t not in STOP))
    vocabulary = set().union(*(c.keys() for c in counts))
    columns = sorted(tuple(c[t] for c in counts) for t in vocabulary)
    return [[j for j, v in enumerate(columns) for _ in range(v[i])] for i in range(len(texts))]


def verify_sources(rows):
    """Optionally compare the frozen feature vectors with public upstream records.

    Live datasets can change. IDs, original ordering, paragraph lengths and
    anonymized token counts must match. No silent replacement on drift.
    """
    from datasets import load_dataset
    qa = list(itertools.islice(load_dataset(QA, "distractor", split="validation", streaming=True), 200))
    documents = {int(d["id"]):clean(d["text"]) for d in itertools.islice(
        load_dataset(DOCS, split="train", streaming=True),2000)}
    assert len(qa) == 200 and len(documents)==2000
    bad = []
    for row in rows:
        try:
            q = qa[row["pos"]]
            assert q["id"]==row["id"] and q["type"]=="bridge"
            titles = list(map(clean,q["context"]["title"]))
            support = list(dict.fromkeys(map(clean,q["supporting_facts"]["title"])))
            assert len(set(t.lower() for t in titles))==10
            assert row["positive"]==[titles.index(t) for t in support]
            snippets = []
            for t,doc_id in zip(titles,row["docids"]):
                matches = [i for i,s in documents.items() if s.startswith(t+": ")]
                assert matches==[doc_id]
                snippets.append(documents[doc_id][len(t)+2:][:LIMIT])
            assert row["lengths"]==list(map(len,snippets))
            assert row["terms"]==anonymize(snippets)
        except (ValueError, KeyError, AssertionError):
            bad.append(row["id"])
    if bad:
        raise ValueError(f"Different or missing source records ({len(bad)}): {bad}")


def similarities(bags):
    """Raw TF, smooth local IDF and cosine similarity. Zero norms map to zero."""
    n = len(bags)
    df = Counter(term for bag in bags for term in set(bag))
    idf = {t: 1.+log((n+1)/(count+1)) for t,count in df.items()}
    w = [{t:c*idf[t] for t,c in Counter(bag).items()} for bag in bags]
    norms = [sqrt(fsum(v*v for v in vector.values())) for vector in w]
    sims = [[0.]*n for _ in range(n)]
    for i,j in itertools.combinations(range(n),2):
        if norms[i] and norms[j]:
            dot = fsum(v*w[j].get(t,0.) for t,v in w[i].items())
            sims[i][j] = sims[j][i] = round(dot/(norms[i]*norms[j]),12)
    return sims


def links(sims, k):
    """Symmetric union of directed k-nearest neighbors, including all boundary ties."""
    edges = set()
    for i,scores in enumerate(sims):
        threshold = sorted(scores,reverse=True)[k-1]
        for j,s in enumerate(scores):
            if s > 0 and s>=threshold:
                edges.add(tuple(sorted((i,j))))
    return [list(e) for e in sorted(edges)]


def graphs(rows):
    randomizer = random.Random(4901)
    result = []
    for row in rows:
        assert len(row["terms"])==len(row["lengths"])==len(set(row["docids"]))==10
        assert all(0<l<=LIMIT for l in row["lengths"])
        scores = similarities(row["terms"])
        blocks = {k:links(scores,k) for k in (1,2,3)}
        # Index-permutation audit. No order-dependent tie breaking.
        order = list(range(10))
        randomizer.shuffle(order)
        recalculated = similarities([row["terms"][i] for i in order])
        for k in blocks:
            pairs = sorted(sorted([order[i],order[j]]) for i,j in links(recalculated,k))
            assert pairs==blocks[k]
        assert len(set(row["positive"]))==2 and all(0<=ix<10 for ix in row["positive"])
        result.append(dict(id=row["id"], nodes=[f"doc_{v}" for v in row["docids"]],
                           positive=sorted(row["positive"]),edges=blocks[2],edges1=blocks[1],edges3=blocks[3]))
    return result


def position_audit(rows, repetitions=20000):
    """Uniform unordered pair per question under the null, not 212 independent draws."""
    pairs = list(itertools.combinations(range(10), 2))
    rng = random.Random(1470)
    observed = Counter(i for r in rows for i in r["positive"])
    statistic = sum(observed[i]**2 for i in range(10))
    ge = 0
    for _ in range(repetitions):
        counts = [0]*10
        for _ in rows:
            i,j = rng.choice(pairs)
            counts[i]+=1
            counts[j]+=1
        ge += sum(c*c for c in counts) >= statistic
    return (ge+1)/(repetitions+1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare only, do not overwrite")
    parser.add_argument("--verify-sources", action="store_true", help="optional replay via Hugging Face datasets")
    args = parser.parse_args()
    rows = read_rows("features.jsonl")
    exclusions = read_rows("exclusions.jsonl")
    assert sorted(x["pos"] for x in rows+exclusions)==list(range(200))
    assert len({r["id"] for r in rows+exclusions})==200
    if args.verify_sources:
        verify_sources(rows)
    out = graphs(rows)
    target=HERE/"graphs.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8"))==out
    else:
        target.write_text("[\n"+",\n".join(json.dumps(r,separators=(",",":")) for r in out)+"\n]\n",
                          encoding="utf-8",newline="\n")
    print("graphs",len(out),"excluded",dict(Counter(x["reason"] for x in exclusions)))
    print("unique document IDs",len(set(d for r in out for d in r["nodes"])))
    print("positions",sorted(Counter(i for r in out for i in r["positive"]).items()))
    print("position audit Monte Carlo p",position_audit(out))
    print("short documents",sum(l<LIMIT for r in rows for l in r["lengths"]))
    for col in ("edges1","edges","edges3"):
        print(col,"total links",sum(len(g[col]) for g in out),
              "empty",sum(not g[col] for g in out),
              "supports linked",sum(g["positive"] in g[col] for g in out))


if __name__=="__main__":
    main()

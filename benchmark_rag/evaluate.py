"""Evaluate the fixed ranked prefix. Write anonymous paired scores only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

from base import data
from generate import Generator
from score import answer, retrieval

GROUPS = {"graphs": ["rag","knn","hybrid","global","protect","hybridW","denseknn"],
          "linear": ["linear"], "hippo": ["hippo"]}
GENERATE = {"rag","knn","hybrid","linear","hippo"}


def ranks(method, info, start, end):
    rows = {}
    for path in sorted(Path("ranks").glob(method+"-*.json")):
        result = json.loads(path.read_text())
        assert result["method"] == method and result["data"] == info["input_sha256"]
        for i, ids in enumerate(result["ids"], result["start"]):
            assert i not in rows and len(set(ids)) == len(ids) == 5
            assert 0 <= min(ids) <= max(ids) < info["corpus"]
            rows[i] = ids
    assert all(i in rows for i in range(start,end)), (method, len(rows), start, end)
    return rows


def run(group, shard, parts, retrieval_only=False):
    docs, questions, info = data()
    n = len(questions)
    assert 0 <= shard < parts <= n
    start, end = n*shard//parts, n*(shard+1)//parts
    methods = GROUPS[group]
    ranked = {m: ranks(m, info, start, end) for m in methods}
    reader = Generator(n_threads=4)
    t0 = time.perf_counter()
    rows = []
    for i in range(start,end):
        q = questions[i]
        common = dict(dataset=info["dataset"], idx=i, n=n, hops=q["hops"],
                      qid=hashlib.sha256(q["id"].encode()).hexdigest()[:16])
        # Exact token matches for the same question have the same greedy output.
        cache = {}
        for m in methods:
            ids = ranked[m][i]
            texts = [docs[k] for k in ids]
            ctx, used, truncated = reader.pack(texts)
            row = dict(common, method=m, context_tokens=len(ctx), used=used,
                       truncated=int(truncated), **retrieval(q, ids, used-int(truncated)))
            if m in GENERATE and not retrieval_only:
                key = tuple(ctx)
                if key not in cache:
                    reader.llm.reset()
                    res = reader.answer(q["question"],texts)
                    assert len(ctx) == res["context_tokens"]
                    cache[key] = dict(prompt_tokens=res["prompt_tokens"],
                                      completion_tokens=res["completion_tokens"],
                                      **answer(q,res["answer"]))
                row.update(cache[key])
            rows.append(row)
        if i == start or (i+1-start)%25 == 0 or i+1 == end:
            print("PROGRESS",i+1-start,end-start,"calls",reader.calls,"seconds",round(time.perf_counter()-t0,2))
    dest = Path("scores")
    dest.mkdir(exist_ok=True)
    file = dest / f"scores-{info['dataset']}-{group}-{shard}.csv"
    with file.open("w",encoding="utf-8",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("SCORE_SHA",file.name,hashlib.sha256(file.read_bytes()).hexdigest())
    for m in methods:
        scores=[r for r in rows if r["method"]==m]
        print("MEANS",m,len(scores),json.dumps({k:sum(r[k] for r in scores)/len(scores)
              for k in ("complete","recall","complete5","recall5","em","f1") if k in scores[0]}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--group",choices=list(GROUPS),required=True)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--parts",type=int,default=1)
    p.add_argument("--retrieval-only",action="store_true")
    run(**vars(p.parse_args()))

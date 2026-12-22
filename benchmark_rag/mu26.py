"""Two fixed out-of-development partitions, matching earlier evaluation hop counts."""
import json
from pathlib import Path
import argparse
from collections import Counter
import fresh22 as f
from load_sets import fetch, norm

QUOTA = {2:731,3:442,4:238}
TRAIN = ("dgslibisey/MuSiQue","763b65f844118a148e92bb88e7de5cb191b4c5dc",
         "musique_ans_v1.0_train.jsonl","83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a")
def pieces(row):
    return {str(part['id']) for part in row['question_decomposition']}

def supports(row):
    return {p for group in f.groups(row,"musique") for p in group}

def main():
    a=argparse.Namespace(partition="E")
    old=fetch("musique")
    dev=f.download("musique")
    f.SOURCES["musique"]=TRAIN
    train=f.download("musique")
    assert len(dev)==2417 and len(train)>19000
    ids={f.qid(row) for row in dev+old}
    texts={f.question_key(row) for row in dev+old}
    old_parts=set().union(*(pieces(r) for r in dev))
    old_sources=set().union(*(supports(r) for r in dev))
    pool=[[] for _ in range(4)]
    count=[Counter() for _ in pool]
    for row in sorted(train,key=lambda r:f.sha("rg-mu23|"+f.qid(r))):
        i=f.qid(row)
        key=f.question_key(row)
        if i in ids or key in texts:continue
        hops=len(row["question_decomposition"])
        dest=next((k for k in range(4) if count[k][hops]<QUOTA[hops]),None)
        if dest is None:continue
        ids.add(i)
        texts.add(key)
        count[dest][hops]+=1
        pool[dest].append(row)
    assert all(c==QUOTA for c in count)
    pool.append([])
    remaining=[]
    for row in sorted(train,key=lambda r:f.sha("rg-mu23|"+f.qid(r))):
        i=f.qid(row)
        key=f.question_key(row)
        if i in ids or key in texts:continue
        remaining.append(row)
        ids.add(i);texts.add(key)
    counts=Counter(len(r["question_decomposition"]) for r in remaining)
    print("RESERVE",counts)
    quota={k:min(counts[k],QUOTA[k]) for k in QUOTA}
    quota[2]+=1411-sum(quota.values())
    for row in remaining:
        h=len(row["question_decomposition"])
        if quota[h]>0:
            pool[-1].append(row)
            quota[h]-=1
    chosen=pool[-1]
    for r in chosen:
        gold={p["idx"] for p in r["paragraphs"] if p["is_supporting"]}
        assert gold=={x["paragraph_support_idx"] for x in r["question_decomposition"]}
    obj,m=f.prepare("musique",chosen,old,fetch("musique_corpus"),set())
    assert m["fully_covered"]==m["queries"]==1411
    other=sum(pool[:-1],[])
    assert not set(map(f.qid,other)).intersection(map(f.qid,chosen))
    assert not set(map(f.question_key,other)).intersection(map(f.question_key,chosen))
    shared=set().union(*(pieces(r) for r in other))
    seen=set().union(*(supports(r) for r in other))
    rows={f.qid(r):r for r in chosen}
    for q in obj["questions"]:
        r=rows[q["id"]]
        q["atoms"]=sorted(pieces(r))
        q["cross"]=int(bool(pieces(r)&shared or supports(r)&seen))
    m.update(split="train",partition=a.partition,full_train=len(train),selection="rg-mu23|id",
             shared_with_other=sum(q["cross"] for q in obj["questions"]),
             any_dev_component=sum(bool(pieces(r)&old_parts) for r in chosen),
             any_dev_support=sum(bool(supports(r)&old_sources) for r in chosen))
    path=Path("corpus")
    path.mkdir(exist_ok=True)
    b=json.dumps(obj,ensure_ascii=False,separators=(",",":")).encode()
    m["input_sha256"]=f.hashlib.sha256(b).hexdigest()
    (path/"input.json").write_bytes(b)
    (path/"data_summary.json").write_text(json.dumps(m))
    print("POOL26",json.dumps(m))

if __name__=="__main__":
    main()

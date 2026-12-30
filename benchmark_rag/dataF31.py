"""Confirm on later questions in a mixed corpus. Old questions are excluded."""
from pathlib import Path
import hashlib,json
from collections import Counter
import fresh22 as f
from load_sets import fetch,prior
import hot22
import mu26

def mu():
    code=mu26
    old=fetch("musique")
    dev=f.download("musique")
    f.SOURCES["musique"]=mu26.TRAIN
    train=f.download("musique")
    ids=set(map(f.qid,dev+old))
    texts=set(map(f.question_key,dev+old))
    pools=[[] for _ in range(4)]
    counts=[Counter() for _ in pools]
    for row in sorted(train,key=lambda r:f.sha("rg-mu23|"+f.qid(r))):
        i=f.qid(row); k=f.question_key(row)
        if i in ids or k in texts:continue
        hops=len(row["question_decomposition"])
        dest=next((z for z in range(4) if counts[z][hops]<code.QUOTA[hops]),None)
        if dest is None:continue
        ids.add(i);texts.add(k);counts[dest][hops]+=1
        pools[dest].append(row)
    assert all(c==code.QUOTA for c in counts)
    rem=[]
    for row in sorted(train,key=lambda r:f.sha("rg-mu23|"+f.qid(r))):
        i=f.qid(row); k=f.question_key(row)
        if i in ids or k in texts:continue
        rem.append(row);ids.add(i);texts.add(k)
    counts=Counter(len(r["question_decomposition"]) for r in rem)
    quota={k:min(counts[k],code.QUOTA[k]) for k in code.QUOTA}
    quota[2]+=1411-sum(quota.values())
    new=[]
    for r in rem:
        h=len(r["question_decomposition"])
        if quota[h]>0:quota[h]-=1
        else:new.append(r)
    old_parts=set().union(*(code.pieces(r) for r in pools[3]+dev))
    old_sources=set().union(*(code.supports(r) for r in pools[3]+dev))
    # Exclude direct evidence or atomic question matches to D and the original dev set.
    eligible=[r for r in new if not (old_parts & code.pieces(r) or old_sources & code.supports(r))]
    eligible.sort(key=lambda r:f.sha("mixed31|"+f.qid(r)))
    print("RESERVE31",len(eligible),Counter(len(r["question_decomposition"]) for r in eligible))
    chosen=eligible[:1200]
    obj,_=f.prepare("musique",chosen,old,fetch("musique_corpus"),set())
    atoms={f.qid(r):sorted(code.pieces(r)) for r in chosen}
    for q in obj["questions"]:q["atoms"]=atoms[q["id"]]
    return obj

def tw():
    t=f.TW
    args=(t,f.download(t),fetch(t),fetch(t+"_corpus"))
    banned=set(map(str,prior(t)))
    prev=set()
    for _ in range(4):
        old,_=f.prepare(*args,banned)
        banned.update(f.qid(r) for r in old["questions"])
        prev.update(f.question_key(r) for r in old["questions"])
        assert len(old["questions"])==1600
    obj,_=f.prepare(*args,banned)
    assert not prev.intersection(map(f.question_key,obj["questions"]))
    return obj

def main():
    hot22.N=200
    hot22.main(offset=5900)
    folder=Path("corpus")
    hot=json.loads((folder/"input.json").read_text())
    docs=[];qs=[];index={}
    for tag,obj in [("musique",mu()),("2wikimultihopqa",tw()),("hotpotqa",hot)]:
        keys={}
        for i,p in enumerate(obj["docs"]):
            if p not in index:
                index[p]=len(docs);docs.append(p)
            keys[i]=index[p]
        for q in obj["questions"]:
            q["support"]=[[keys[j] for j in g] for g in q["support"]]
            q["tag"]=tag
            qs.append(q)
    b=json.dumps(dict(docs=docs,questions=qs),ensure_ascii=False,separators=(",",":")).encode()
    m=dict(dataset="mixed",corpus=len(docs),queries=len(qs),sizes=Counter(q["tag"] for q in qs),
           input_sha256=hashlib.sha256(b).hexdigest())
    (folder/"input.json").write_bytes(b)
    (folder/"data_summary.json").write_text(json.dumps(m))
    print("MIXED31",m)
if __name__=="__main__":main()

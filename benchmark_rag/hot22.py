"""Independent third check, evaluate on unseen HotpotQA validation IDs."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import pyarrow.parquet as pq
from fresh22 import label_groups,question_key,sha,qid
from load_sets import fetch,prior,norm,prepare

REV="1908d6afbbead072334abe2965f91bd2709910ab"
URL=f"https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/{REV}/distractor/validation-00000-of-00001.parquet"
SHA="c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
N=1600
def context(r):
    c=r["context"]
    return list(zip(c["title"],c["sentences"]))

def main(offset=0):
    raw=subprocess.check_output(["curl","-fsSL","--retry","5","--max-time","300",URL])
    assert hashlib.sha256(raw).hexdigest()==SHA
    rows=pq.read_table(io.BytesIO(raw)).to_pylist()
    old=fetch("hotpotqa")
    banned=prior("hotpotqa")|{qid(r) for r in old}
    old_text={question_key(r) for r in old}
    old_text.update(question_key(r) for r in rows if qid(r) in banned)
    train_titles=set()
    for d in ("2wikimultihopqa","musique"):
        old_text.update(question_key(r) for r in fetch(d))
        train_titles.update(norm(p["title"]).casefold() for p in fetch(d+"_corpus"))
    chosen=[]
    seen=set()
    for r in sorted(rows,key=lambda x:sha("transfer22|"+qid(x))):
        k=question_key(r)
        if qid(r) in banned or k in old_text or k in seen:continue
        seen.add(k)
        chosen.append(r)
        if len(chosen)==N+offset:break
    previous=chosen[:offset]
    chosen=chosen[offset:]
    assert not set(map(qid,previous)).intersection(map(qid,chosen))
    assert not set(map(question_key,previous)).intersection(map(question_key,chosen))
    assert len(chosen)==N==len(set(qid(r) for r in chosen))
    keys=sorted(set((t,"".join(s)) for r in chosen for t,s in context(r)))
    corpus=[dict(title=t,text=s) for t,s in keys]
    data=[]
    for r in chosen:
        sf=r["supporting_facts"]
        data.append(dict(id=qid(r),question=r["question"],answer=r["answer"],
                         context=context(r),supporting_facts=list(zip(sf["title"],sf["sent_id"]))))
    obj,stats=prepare("hotpotqa",corpus,data,banned)
    byid={qid(r):r for r in chosen}
    for q in obj["questions"]:
        doc=byid[q["id"]]
        titles={norm(t).casefold() for t in doc["supporting_facts"]["title"]}
        q["seen_title"]=int(bool(titles&train_titles))
        q["kind"]=doc["type"]
    sizes=label_groups(obj["questions"])
    stats.update(sampling="sha256(transfer22|id)",source_revision=REV,source_sha256=SHA,
                 groups=len(sizes),largest=max(sizes.values()),release_rows=len(rows))
    assert stats["queries"]==stats["fully_covered"]==N
    p=Path("corpus")
    p.mkdir(exist_ok=True)
    b=json.dumps(obj,ensure_ascii=False,separators=(",",":")).encode()
    stats["input_sha256"]=hashlib.sha256(b).hexdigest()
    (p/"input.json").write_bytes(b)
    (p/"data_summary.json").write_text(json.dumps(stats))
    print("HOT_DATA",json.dumps(stats))

if __name__=="__main__":
    main()

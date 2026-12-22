"""Transfer stress tests. Only article text/headers and raw questions reach retrieval."""
from pathlib import Path
import ast, io, json, csv, hashlib, subprocess
from collections import Counter,defaultdict
from urllib.parse import unquote
import pyarrow.parquet as pq

def prepare(tag):
    files={}
    def read(base,name):
        url="https://huggingface.co/datasets/"+base+"/"+name
        b=subprocess.check_output(["curl","-fsSL","--retry","4","--max-time","240",url])
        files[name]=hashlib.sha256(b).hexdigest()
        if name.endswith(".parquet"):return pq.read_table(io.BytesIO(b)).to_pylist()
        if name.endswith(".json"):return json.loads(b)
        return list(csv.DictReader(io.StringIO(b.decode("utf-8-sig")),delimiter="\t"))
    def short(s):return " ".join((s or "").split()[:100])
    def clean(s):return " ".join(s.split())
    docs=[];questions=[];counts=Counter()
    def add(i,q,groups):
        if len(groups)<2:
            counts["less_than_two"]+=1
            return
        if not all(groups):counts["missing_reference"]+=1
        if len(groups)>5:counts["over_five"]+=1
        questions.append(dict(id=tag+"-"+str(i),question=q,support=groups))
    if tag=="qasc":
        base="allenai/qasc/resolve/a34ba204eb9a33b919c10cc08f4f1c8dae5ec070/data"
        train,val=[read(base,k+"-00000-of-00001.parquet") for k in ("train","validation")]
        keys=sorted({clean(r[k]) for r in train+val for k in ("fact1","fact2")})
        where={v:i for i,v in enumerate(keys)}
        docs=["\n"+v for v in keys]
        for r in val:
            ids=list(dict.fromkeys(where[clean(r[k])] for k in ("fact1","fact2")))
            add(r["id"],r["question"],[[j] for j in ids])
    elif tag=="news":
        base="yixuantt/MultiHopRAG/resolve/71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82"
        articles=read(base,"corpus.json")
        qs=read(base,"MultiHopRAG.json")
        where=defaultdict(list)
        for i,r in enumerate(articles):
            where[r["url"].strip()].append(i)
            docs.append(clean(r["title"])+"\n"+short(r["body"]))
        counts["duplicate_urls"]=len(articles)-len(where)
        for i,r in enumerate(qs):
            keys=list(dict.fromkeys(e["url"].strip() for e in r["evidence_list"]))
            add(i,r["query"],[where[k] for k in keys])
    elif tag=="frames":
        qs=read("google/frames-benchmark/resolve/01448f9500f3a1d19d442c74b5c0f18b63bc7abc","test.tsv")
        articles=read("parasail-ai/frames-benchmark-wikipedia/resolve/7aae7084416224f1530aaae5b6fda673787f4122/data","train-00000-of-00001.parquet")
        def key(url):
            return unquote(url.split("/wiki/")[-1]).replace("_"," ").split("#")[0].strip().casefold()
        where=defaultdict(set)
        for i,r in enumerate(articles):
            title=unquote(r["title"]).replace("_"," ")
            docs.append(clean(title)+"\n"+short(r["text"]))
            if not r["text"]:counts["empty_text"]+=1
            for u in [r["link"]]+list(r["original_link"] or []):
                if u:where[key(u)].add(i)
        for i,r in enumerate(qs):
            urls=ast.literal_eval(r["wiki_links"])
            groups=[];covered=set()
            for u in dict.fromkeys(key(u) for u in urls):
                cand=where[u]
                if covered.intersection(cand):
                    counts["aliases"]+=1
                    continue
                groups.append(sorted(cand));covered.update(cand)
            add(i,r["Prompt"],groups)
    else:raise ValueError(tag)
    assert len(questions)>300 and len(docs)>200
    obj=dict(docs=docs,questions=questions)
    raw=json.dumps(obj,ensure_ascii=False,separators=(",",":")).encode()
    report=dict(dataset=tag,corpus=len(docs),queries=len(questions),files=files,
           hops=dict(Counter(len(q["support"]) for q in questions)),**counts,
           input_sha256=hashlib.sha256(raw).hexdigest())
    p=Path("corpus")
    p.mkdir(exist_ok=True)
    (p/"input.json").write_bytes(raw)
    (p/"data_summary.json").write_text(json.dumps(report))

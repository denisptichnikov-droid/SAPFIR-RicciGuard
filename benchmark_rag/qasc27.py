"""Evaluation only. Never supply QASC training labels to a fitted model."""
import sys,io,json,hashlib,subprocess
from pathlib import Path
import numpy as np
from base import data,encoder
from fresh22 import question_key
from outside26 import prepare
from bank26 import make
from summary23 import cluster

def run(j):
    import pyarrow.parquet as pq
    prepare("qasc")
    docs,dev,meta=data()
    ref=next(r for r in json.loads((Path(__file__).parent/"results26"/"pools.json").read_text()) if r["dataset"]=="qasc")
    assert ref["input_sha256"]==meta["input_sha256"]
    rev="a34ba204eb9a33b919c10cc08f4f1c8dae5ec070"
    name="train-00000-of-00001.parquet"
    url="https://huggingface.co/datasets/allenai/qasc/resolve/"+rev+"/data/"+name
    raw=subprocess.check_output(["curl","-fsSL","--retry","5",url])
    assert hashlib.sha256(raw).hexdigest()==ref["files"][name]
    rows=pq.read_table(io.BytesIO(raw),columns=["id","question","fact1","fact2"]).to_pylist()
    assert len(rows)==8134 and len(docs)==len(set(docs))
    gids={s:i for i,s in enumerate(docs)}
    seen={question_key(q) for q in dev}
    did={q["id"] for q in dev}
    banned={i for q in dev for g in q["support"] for i in g}
    questions=[];ids=[];gold=[]
    for r in sorted(rows,key=lambda x:x["id"]):
        k=question_key(r)
        if k in seen or "qasc-"+r["id"] in did:continue
        support=[gids["\n"+" ".join(r[t].split())] for t in ("fact1","fact2")]
        if support[0]==support[1]:continue
        seen.add(k)
        questions.append(r["question"])
        ids.append(r["id"])
        gold.append(support)
    assert len(set(ids))==len(ids)
    strict=np.asarray([not banned.intersection(l) for l in gold])
    masks=[]
    for trial in range(31):
        used=set();take=np.zeros(len(ids),bool)
        prefix="independent27|" if trial==0 else f"sensitivity27-{trial}|"
        for k in sorted(np.flatnonzero(strict),key=lambda i:hashlib.sha256((prefix+ids[i]).encode()).digest()):
            if used.intersection(gold[k]):continue
            used.update(gold[k]);take[k]=True
        assert len(used)==2*int(take.sum())
        masks.append(take)
    blocks=[dict(np.load("part%d.npz"%k)) for k in range(4)]
    assert all(str(t["sha"])==meta["input_sha256"] for t in blocks)
    D,S=[np.concatenate([b[k] for b in blocks]) for k in ("D","sizes")]
    assert len(docs)==len(D)==len(S) and S.max()*5<=1024
    sl=slice(j*len(ids)//12,(j+1)*len(ids)//12)
    questions=questions[sl]
    model=encoder()
    Q=model.encode(questions,batch_size=64,normalize_embeddings=True,show_progress_bar=False)
    from route22 import Mentions
    from windows22 import mask_question
    G=Mentions(docs)
    assert not G.degree.any()
    clean=[mask_question(G,q) for q in questions]
    if clean==questions:R=Q
    else:
        import warnings
        warnings.warn("Nontrivial normalization, recomputing masked embeddings")
        R=model.encode(clean,batch_size=64,normalize_embeddings=True,show_progress_bar=False)
    a,idx=make(docs,questions,D,Q,R,S)
    print("LOCKED27",len(ids),int(strict.sum()),int(masks[0].sum()),j,hashlib.sha256(idx.tobytes()).hexdigest())
    refs=np.asarray(gold)[sl]
    bits=(idx==refs[:,0,None]).astype(np.int32)+2*(idx==refs[:,1,None])
    np.savez_compressed("bank27_%02d.npz"%j,**a,gold=bits,n=np.full(len(idx),2),
           strict=strict[sl],masks=np.array(masks).T[sl],supports=refs,
           qid=[hashlib.sha256(("qasc-"+k).encode()).hexdigest()[:16] for k in ids[sl]])

if __name__=="__main__":run(int(sys.argv[1]))

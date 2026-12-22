"""Audit exported search, 14-candidate recall, stricter overlap and frozen model counterfactual."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from base import data
from portable23 import Index
from portable22 import Index as Prior
from rank23 import measures
from load_sets import fetch,norm
from fresh22 import download,passages
from emit22 import emit

docs,qs,info=data()
part=info["partition"]
z=np.load("arrays/features.npz")
r=np.load("views/windows.npz")
expected=json.loads(Path("ref/new23-0.json").read_text())
ref0=json.loads(Path("ref/old23-0.json").read_text())
assert ref0["data"]==expected["data"]==str(z["sha"])==str(r["sha"])==info["input_sha256"]
questions=[q["question"] for q in qs]
D=z["D"];Q=z["Q"];R=r["R"];sizes=z["sizes"]
t=time.perf_counter()
idx=Index(docs,"model/musique23.json.gz",D=D,sizes=sizes)
t1=time.perf_counter()
res=idx.search(questions,Q,R,detail=True)
end=time.perf_counter()
pred=[j[0] for j in res]
equal=sum(p==a for p,a in zip(pred,expected["ids"]))
print("SAME23",part,equal,len(qs),"index",t1-t,"query",end-t1)
assert len(pred)==len(expected["ids"])==len(qs) and equal==len(qs)
old=idx.search(questions,Q,R,policy="old",detail=True)
start=time.perf_counter()
prev=Prior(docs,Path(__file__).parent/"results22"/"musique.json.gz",D=D)
t2=time.perf_counter()
prior=prev.search(questions,Q,R)
finish=time.perf_counter()
equal0=sum(p==a for p,a in zip(prior,ref0["ids"]))
print("SAME22",part,equal0,len(qs),"index",t2-start,"query",finish-t2)
# Label access below for diagnostics only. A single physical model is used with both policies.
dev={(norm(r["title"]),norm(r["text"])) for r in fetch("musique_corpus")}
for row in download("musique"):
    dev.update(passages(row,"musique"))
seen={j for j,s in enumerate(docs) if tuple(s.split("\n",1)) in dev}
ids=[]; values=[]
for i,q in enumerate(qs):
    ids.append(hashlib.sha256(q["id"].encode()).hexdigest()[:16])
    gold={g[0] for g in q["support"]}
    new5,c14,c64=res[i]
    fixed5,f14,orig=old[i]
    assert set(orig[:48])==set(c64[:48])
    support=lambda s:int(gold.issubset(s))
    values.append([int(not seen.intersection(gold)),support(c14),support(f14),
          support(idx.packed(new5)),support(idx.packed(fixed5)),support(idx.packed(ref0["ids"][i])),
          support(c64),support(orig)])
path=Path("audit"+part+".npz")
np.savez_compressed(path,qid=ids,values=np.array(values,np.uint8),fields=["clean","new14","fixed14",
                    "new","fixed","old","new64","old64"],timing=[t1-t,end-t,t2-start,finish-t2],same22=equal0)
print("AUDIT23",part,np.mean(values,axis=0))
emit(path)

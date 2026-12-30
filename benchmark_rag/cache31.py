"""Compute exactly the same contiguous MiniLM batches as cache22.py, in four jobs."""
import sys
import numpy as np
from base import data,encoder
from generate import Generator
from windows22 import mask_question
from route22 import Mentions
if __name__=="__main__":
    docs,qs,info=data()
    import json
    manifest=json.loads((__import__("pathlib").Path(__file__).parent/"results"/"data_summary.json").read_text())
    assert info["input_sha256"]==next(o["input_sha256"] for o in manifest if o["dataset"]==info["dataset"])
    j=int(sys.argv[1])
    assert 0<=j<4
    first,last=[64*(i*((len(docs)+63)//64)//4) for i in [j,j+1]]
    tok=Generator(n_threads=4,vocab_only=True)
    sizes=np.array([[len(tok._ids(f"[{r}] {p.strip()}\n\n")) for r in range(1,6)]
                    for p in docs[first:last]],dtype=np.int32)
    model=encoder()
    def embed(sentences):
        return model.encode(sentences,batch_size=64,normalize_embeddings=True,show_progress_bar=False)
    extra={}
    if j==0:extra["Q"]=embed([q["question"] for q in qs])
    if j==1:
        G=Mentions(docs)
        extra["R"]=embed([mask_question(G,q["question"]) for q in qs])
    np.savez("part%d.npz"%j,sha=info["input_sha256"],first=first,sizes=sizes,
             D=embed(docs[first:last]),**extra)

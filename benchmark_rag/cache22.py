"""Cache public-corpus embedding similarities and exact Qwen pack lengths, no labels."""
from base import data, encoder
from generate import Generator
import numpy as np
from pathlib import Path
import time

if __name__=="__main__":
    docs,qs,info=data()
    start=time.perf_counter()
    out=Path("arrays")
    out.mkdir(exist_ok=True)
    reader=Generator(n_threads=4)
    sizes=np.array([[len(reader._ids(f"[{i}] {p.strip()}\n\n")) for i in range(1,6)] for p in docs],dtype=np.int32)
    assert np.all(sizes>0)
    del reader
    model=encoder()
    D=model.encode(docs,batch_size=64,normalize_embeddings=True,show_progress_bar=False)
    Q=model.encode([q["question"] for q in qs],batch_size=64,normalize_embeddings=True,show_progress_bar=False)
    np.savez(out/"features.npz",sizes=sizes,D=D,Q=Q,sha=info["input_sha256"])
    print("CACHED",info["dataset"],D.shape,Q.shape,round(time.perf_counter()-start,1))

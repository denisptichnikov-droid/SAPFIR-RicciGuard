"""Generate the masked question embeddings once for all methods, without any labels."""
import numpy as np
from pathlib import Path
from base import data,encoder
from route22 import Mentions
from windows22 import mask_question

if __name__=="__main__":
    docs,qs,info=data()
    g=Mentions(docs)
    emb=encoder().encode([mask_question(g,q["question"]) for q in qs],batch_size=64,
                         normalize_embeddings=True,show_progress_bar=False)
    np.savez("windows.npz",R=emb,sha=info["input_sha256"])
    print("POOL23",Path("corpus/data_summary.json").read_text())

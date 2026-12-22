"""Measure exactly when the optimized chain can skip the old search."""
from pathlib import Path
import tempfile
import os
import hashlib
import numpy as np
from gate24 import TitleGate
from data25 import main
from base import data
from emit22 import emit

def collect():
    file=Path.cwd()/"eligible25.npz"
    arrays={}
    for tag in ("musique","2wikimultihopqa","hotpotqa"):
        with tempfile.TemporaryDirectory() as t:
            home=Path.cwd()
            try:
                os.chdir(t)
                Path("data").symlink_to(Path(__file__).resolve().parents[1]/"data",target_is_directory=True)
                main(tag)
                docs,qs,info=data()
                g=TitleGate(docs)
                eligible=[any(len(k)>=2 and g.count[k]==1 for k in g.matches(q["question"])) for q in qs]
                arrays[tag+"_eligible"]=np.array(eligible)
                arrays[tag+"_sha"]=info["input_sha256"]
                arrays[tag+"_qid"]=[hashlib.sha256(q["id"].encode()).hexdigest()[:16] for q in qs]
            finally:
                os.chdir(home)
    np.savez_compressed(file,**arrays)
    emit(file)

if __name__=="__main__":collect()

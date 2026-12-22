"""Audit search invocations for the conditional implementation."""
from pathlib import Path
import numpy as np

def verify(root):
    a=np.load(root/"eligible25.npz")
    z=np.load(root/"study25.npz")
    for tag in ("musique","2wikimultihopqa","hotpotqa"):
        assert a[tag+"_sha"]==z[tag+"_sha"]
        assert np.array_equal(a[tag+"_qid"],z[tag+"_qid"])
        old=z[tag+"_gates"][:,1]
        possible=a[tag+"_eligible"]
        assert not np.any(old&~possible)
        print("CALLS25",tag,len(old),"old_only",old.sum(),"new_only",(~possible).sum(),
              "both",(possible&~old).sum(),"mean",1+np.mean(possible&~old))

if __name__=="__main__":verify(Path(__file__).parent/"results25")

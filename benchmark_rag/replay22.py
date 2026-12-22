"""Run from the root with Python 3.11, numpy 1.26.4 and scipy 1.15.3.
Verify frozen archives, recompute all primary and secondary estimates and
check each published table. Does not download articles or invoke a model.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import numpy as np
from paired22 import write,bootstrap
from diagnose22 import study
from emit22 import emit

ROOT=Path(__file__).parent
DATA=ROOT/"results22"

def transfer(dest):
    z=np.load(DATA/"transfer.npz")
    groups,info2,seen,complete,recall=(z[k] for k in ("groups","kind","seen","complete","recall"))
    names=list(z["methods"])
    assert names[:2]==["boostMasked","simple"]
    assert len(set(z["qids"]))==len(complete)==1600
    _,group=np.unique(groups,return_inverse=True)
    delta=complete[:,:1]-complete
    sums=np.zeros((len(set(group)),len(names)))
    np.add.at(sums,group,delta)
    ci=np.quantile(bootstrap(sums,np.bincount(group),20261222,5000),[.025,.975],axis=0)
    out=[]
    for flag,mask in [("all",seen>=0),("no_training_title",seen==0),("bridge",info2=="bridge"),
                      ("comparison",info2=="comparison")]:
        for j,m in enumerate(names):
            out.append(dict(subset=flag,method=m,n=mask.sum(),complete=complete[mask,j].mean(),
                 recall=recall[mask,j].mean(),delta=delta[mask,j].mean(),
                 group_lo=ci[0,j] if flag=="all" else "",group_hi=ci[1,j] if flag=="all" else ""))
    write(dest/"transfer.csv",out)

def run(dest,emit_changes):
    if not __debug__:raise RuntimeError("Run without -O")
    for f,(size,h) in json.loads((DATA/"manifest.json").read_text()).items():
        payload=(DATA/f).read_bytes()
        assert len(payload)==size and hashlib.sha256(payload).hexdigest()==h,f
    dest.mkdir(exist_ok=True,parents=True)
    if dest.resolve()==DATA.resolve():raise ValueError("Choose a separate output directory")
    for f,source in (("archive22.py","retrieval.npz"),("answer22.py","answers.npz")):
        subprocess.run([sys.executable,str(ROOT/f),"--path",str(DATA/source),"--out",str(dest)],check=True)
    transfer(dest)
    study(DATA,dest,True)
    with np.load(DATA/"retrieval.npz") as z:
        assert len(z["methods"])==35
    for name in ("summary","contrasts","diagnostics","answers","answer_contrasts","transfer",
                 "alignment","connectivity","response_changes"):
        f=name+".csv"
        if emit_changes and name=="response_changes":
            emit(dest/f)
            continue
        assert (dest/f).read_bytes()==(DATA/f).read_bytes(),f
        print("EXACT",f)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("rebuilt"))
    p.add_argument("--emit-new-table",action="store_true")
    args=p.parse_args()
    run(args.out,args.emit_new_table)

"""Linux rebuild of the two main systems and optional additional controls, no CI artifacts.
Uses a new output directory. Set --qa for full serial generation (several CPU hours).
"""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys
import json

HERE=Path(__file__).resolve().parent
ENV={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4",
     "TOKENIZERS_PARALLELISM":"false","PYTHONHASHSEED":"0"}

def call(cwd,script,*args):
    print("RUN",cwd,script,*args,flush=True)
    subprocess.run([sys.executable,str(HERE/script),*map(str,args)],cwd=cwd,env=ENV,check=True)

def mount(dest,src):
    dest.symlink_to(src,target_is_directory=src.is_dir())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("--all",action="store_true",help="also rerun the four extra candidate policies")
    parser.add_argument("--qa",action="store_true",help="also run both readers")
    a=parser.parse_args()
    root=a.directory.resolve()
    root.mkdir(exist_ok=False,parents=True)
    common=root/"mini"
    common.mkdir()
    stored=HERE/"results23"
    policies=["similar","old"]+(["bridge","semantic","words","feedback"] if a.all else [])
    train=root/"train"
    train.mkdir()
    mount(train/"mini",common)
    call(train,"load_sets.py","--dataset","musique","--out","corpus")
    call(train,"cache22.py")
    call(train,"windows22.py")
    (train/"views").mkdir()
    (train/"windows.npz").rename(train/"views/windows.npz")
    for policy in policies:
        call(train,"features23.py",policy,"--train")
        folder=train/("bank-dev-"+policy)
        folder.mkdir()
        (train/"features23.npz").rename(folder/"features23.npz")
    call(train,"export23.py")
    for part in ("A","B"):
        work=root/part
        test=work/"test"
        test.mkdir(parents=True)
        mount(work/"train",train)
        mount(test/"mini",common)
        mount(test/"qwen.gguf",train/"qwen.gguf")
        call(test,"data23.py",part)
        pool=json.loads((test/"corpus/data_summary.json").read_text())
        ref=json.loads((stored/"pools.json").read_text())
        assert pool["input_sha256"]==next(m["input_sha256"] for m in ref if m["partition"]==part)
        call(test,"cache22.py")
        call(test,"mask23.py")
        (test/"views").mkdir()
        (test/"windows.npz").rename(test/"views/windows.npz")
        for policy in policies:
            call(test,"features23.py",policy)
            call(work,"locked23.py",policy)
        if a.qa:
            call(test,"qa22.py","--methods","old23","new23","--shard",0,"--parts",1)
            dest=root/"responses"/("qa23-"+part+"-0")
            dest.mkdir(parents=True)
            for s in (test/"scores").glob("scores*.csv"):shutil.copy2(s,dest/s.name)
    if a.all:
        call(root,"summary23.py","--folder",root)
        if a.qa:call(root,"answers23.py","--folder",root/"responses")
    print("Each per-pool score archive is in the corresponding products directory.")

if __name__=="__main__":
    main()

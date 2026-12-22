"""Rebuild retrieval and (optionally) answers using the pinned public sources.
Run on Linux with a NEW destination directory. Needs no Actions artifacts.
Use replay22.py to reproduce statistics without downloads or model inference.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
TASKS = ("2wikimultihopqa", "musique")
ENV = {**os.environ, "OPENBLAS_NUM_THREADS":"1", "MKL_NUM_THREADS":"4",
       "OMP_NUM_THREADS":"4", "PYTHONHASHSEED":"0", "TOKENIZERS_PARALLELISM":"false"}

def run(cwd, script, *args):
    print("Running", script, *args, "in", cwd, flush=True)
    subprocess.run([sys.executable, str(HERE/script), *map(str,args)],
                   cwd=cwd, env=ENV, check=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    opt = p.add_mutually_exclusive_group()
    opt.add_argument("--qa", action="store_true", help="also generate and evaluate short answers")
    opt.add_argument("--check-pools", action="store_true", help="verify public downloads and exit")
    a = p.parse_args()
    root = a.directory.resolve()
    root.mkdir(exist_ok=False, parents=True)
    shared = root/"mini"
    shared.mkdir()
    rankings = root/"rankings"
    rankings.mkdir()
    answers = root/"responses"
    answers.mkdir()
    manifest = json.loads((HERE/"results22"/"pools.json").read_text())

    def work(name):
        w = root/name
        w.mkdir()
        (w/"data").symlink_to(HERE.parent/"data", target_is_directory=True)
        (w/"mini").symlink_to(shared, target_is_directory=True)
        return w

    def encode(w, windows=True):
        if (root/"qwen.gguf").exists():
            (w/"qwen.gguf").symlink_to(root/"qwen.gguf")
        run(w, "cache22.py")
        if not (root/"qwen.gguf").exists():
            shutil.copyfile(w/"qwen.gguf", root/"qwen.gguf")
        if windows:
            run(w, "windows22.py")
            (w/"views").mkdir()
            (w/"windows.npz").rename(w/"views"/"windows.npz")

    def verify(w, d):
        h = hashlib.sha256((w/"corpus"/"input.json").read_bytes()).hexdigest()
        if h != next(r["input_sha256"] for r in manifest if r["dataset"] == d):
            raise ValueError(f"{d} raw pool differs from the published manifest")
        print("VERIFIED_POOL", d, h, flush=True)

    for d in TASKS:
        w = work("dev-"+d)
        run(w, "load_sets.py", "--dataset", d, "--out", "corpus")
        info = json.loads((w/"corpus"/"data_summary.json").read_text())
        assert info["queries"] == 1000
        w = work("eval-"+d)
        run(w, "fresh22.py", "--dataset", d, "--out", "corpus")
        verify(w, d)
    hot = work("transfer")
    run(hot, "hot22.py")
    verify(hot, "hotpotqa")
    if a.check_pools:
        return

    for d in TASKS:
        w = root/("dev-"+d)
        encode(w)
        run(w, "views22.py")
        (hot/d).symlink_to(w, target_is_directory=True)
    for d, other in (TASKS, TASKS[::-1]):
        w = root/("eval-"+d)
        encode(w)
        (w/"train").symlink_to(root/("dev-"+d), target_is_directory=True)
        (w/"other").symlink_to(root/("dev-"+other), target_is_directory=True)
        run(w, "confirm22.py")
        for r in (w/"result").glob("scores22*.csv"):
            shutil.copy2(r, rankings/r.name)
    methods = list(np.load(HERE/"results22"/"retrieval.npz")["methods"])
    run(root, "archive22.py", "--folder", rankings, "--methods", *methods)
    encode(hot, False)
    run(hot, "transfer22.py")
    if a.qa:
        for d in TASKS:
            w = root/("eval-"+d)
            (w/"ranks").symlink_to(w/"result"/"ranks", target_is_directory=True)
            run(w, "qa22.py", "--methods", "contrastBoost", "simple", "weighted",
                "--shard", 0, "--parts", 1)
            for s in (w/"scores").glob("scores*.csv"):
                shutil.copy2(s, answers/s.name)
        run(root, "answer22.py", "--folder", answers, "--ranking", rankings)
    print("Results", root/"tables", hot/"transfer"/"transfer.csv")

if __name__ == "__main__":
    main()

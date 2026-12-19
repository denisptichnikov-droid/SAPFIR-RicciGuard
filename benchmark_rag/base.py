"""Shared shuffled corpus and pinned MiniLM. No generator calls in this file."""
from pathlib import Path
import json
import hashlib
import subprocess
import numpy as np


def data():
    info = json.loads(Path("corpus/data_summary.json").read_text())
    obj = json.loads(Path("corpus/input.json").read_text())
    order = np.random.default_rng(20261219).permutation(len(obj["docs"]))
    remap = np.argsort(order)
    passages = [obj["docs"][j] for j in order]
    for q in obj["questions"]:
        q["support"] = [[int(remap[v]) for v in group] for group in q["support"]]
    return passages, obj["questions"], info


def encoder():
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    directory = Path("mini")
    rev = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    url = f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{rev}"
    files = ["config.json","config_sentence_transformers.json","model.safetensors",
             "modules.json","sentence_bert_config.json","special_tokens_map.json","tokenizer.json",
             "tokenizer_config.json","vocab.txt","1_Pooling/config.json"]
    for file in files:
        dest=directory/file
        dest.parent.mkdir(exist_ok=True,parents=True)
        if not dest.exists():
            subprocess.run(["curl","-fsSL","--retry","4","--max-time","240",
                            url+"/"+file,"-o",str(dest)],check=True)
    return SentenceTransformer(str(directory.resolve()), device="cpu", local_files_only=True)


def save(name, rankings, info, stats, start=0):
    path = Path("ranks")
    path.mkdir(exist_ok=True)
    ids = [[int(v) for v in row] for row in rankings]
    assert all(0 < len(r) <= 5 and len(set(r))==len(r) and min(r)>=0 and max(r)<info["corpus"] for r in ids)
    out = dict(method=name, data=info["input_sha256"], start=start, ids=ids, stats=stats)
    (path/f"{name}-{start}.json").write_text(json.dumps(out,default=str))
    print("RANKS",name,info["dataset"],start,len(ids),json.dumps(stats,default=str),flush=True)

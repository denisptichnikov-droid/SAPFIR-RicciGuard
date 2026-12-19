"""Reconstruct protocol 4 partitions. Run from repository root on Linux."""
import base64
import csv
import hashlib
import json
import multiprocessing as mp
import pickle
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1] / "knowledge_cores" / "mathlib"
sys.path.insert(0, str(ROOT))
import chunks
import clust
import flowfast


def reference(tag):
    return json.loads((ROOT / "out" / f"clust_{tag}.json").read_text())


def prepare():
    # Keep only endpoints in the 11 areas. chunks.chunk applies its own
    # area filter again, so the induced subgraphs are unchanged.
    areas = set().union(*chunks.CHUNKS.values())
    meta = {}
    with (chunks.D / "metrics.csv").open(encoding="utf-8-sig") as src:
        for row in csv.DictReader(src):
            p = row["file_module"].split(".")
            if len(p) >= 3 and p[0] == "Mathlib" and p[1] in areas:
                meta[row["name"]] = (row["file_module"],)
    edges = set()
    with (chunks.D / "mathlib_edges.csv").open() as src:
        for k, row in enumerate(csv.reader(src)):
            a, b, flag = row[:3]
            if flag == "True" and a != b and a in meta and b in meta:
                edges.add((a, b))
    assert k == 8436366, k
    # Keep any full explore.py cache intact on local reruns.
    with tempfile.TemporaryDirectory() as tmp:
        original = chunks.D
        try:
            chunks.D = Path(tmp)
            save_graphs(meta, edges)
        finally:
            chunks.D = original


def save_graphs(meta, edges):
    with (chunks.D / "explicit.pkl").open("wb") as dst:
        pickle.dump((meta, edges), dst)
    Path("graphs").mkdir(exist_ok=True)
    for tag in "ABC":
        names, A, lab = chunks.chunk(tag)
        rng = np.random.default_rng(clust.HIDE_SEED)
        hid = set(rng.choice(len(A), len(A) // 10, replace=False).tolist())
        tr = [e for k, e in enumerate(A) if k not in hid]
        n0 = len(names)
        i, j = np.array(sorted({(min(e), max(e)) for e in tr})).T
        g = csr_matrix((np.ones(len(i)), (i, j)), shape=(n0, n0))
        _, comp = connected_components(g, directed=False)
        keep = comp == np.bincount(comp).argmax()
        n = int(keep.sum())
        new = -np.ones(n0, int)
        new[keep] = np.arange(n)
        tr = [(new[a], new[b]) for a, b in tr if keep[a] and keep[b]]
        und = sorted({(min(e), max(e)) for e in tr})
        truth = np.stack([np.unique(col, return_inverse=True)[1]
                          for col in np.array(lab)[keep].T])
        stats = dict(n_before=n0, n=n, edges=len(und), dropped=n0-n,
                     hidden_tests=sum(int(keep[A[i][0]] and keep[A[i][1]]) for i in hid),
                     targets=[int(v.max()+1) for v in truth])
        print(tag, stats)
        ref = reference(tag)
        assert all(ref[k] == v for k, v in stats.items()), tag
        np.savez_compressed(f"graphs/{tag}.npz", und=und, truth=truth[1:])


def share(key, arr):
    # Also log a compact copy of public integer assignments for inspection.
    raw = np.asarray(arr, dtype="<u2").tobytes()
    code = base64.b64encode(zlib.compress(raw, 9)).decode()
    print("DIGEST", key, hashlib.sha256(raw).hexdigest())
    for i in range(0, len(code), 3000):
        print("LABELS", key, i, code[i:i+3000])


def partition(task):
    method, seed, level = task
    m = clust.matched(n, und, weights[method].tolist(), targets[level], seed)
    print("fit", tag, method, seed, level + 2, int(m.max()+1), flush=True)
    return task, m


def recover(tag, methods):
    global n, und, weights, targets
    data = np.load(f"graphs/{tag}.npz")
    P, truth = data["und"], data["truth"]
    n = truth.shape[1]
    und = list(map(tuple, P))
    targets = [int(x.max()+1) for x in truth]
    deg = np.bincount(P.ravel(), minlength=n)
    weights = {"U": np.exp(-np.ones(len(P))**2),
               "G": 1 / np.sqrt(deg[P[:, 0]] * deg[P[:, 1]])}
    if "J" in methods:
        nb = [set() for _ in range(n)]
        for a, b in und:
            nb[a].add(b)
            nb[b].add(a)
        weights["J"] = np.array([.01 + len(nb[a] & nb[b])/len(nb[a] | nb[b])
                                 for a, b in und])
        share(tag+"T", np.vstack([truth, deg]))
        share(tag+"E", P)
    if "R" in methods:
        lengths = np.ones(len(P))
        for method in "KR":
            lengths = np.maximum(lengths*flowfast.step(n, P, lengths), flowfast.FLOOR)
            lengths = lengths/lengths.mean()
            weights[method] = np.exp(-lengths**2)
    tasks = [(m, s, l) for m in methods for s in clust.SEEDS for l in (0, 1)]
    with mp.get_context("fork").Pool(4) as pool:
        parts = dict(pool.imap_unordered(partition, tasks))
    Path("labels").mkdir(exist_ok=True)
    for m in methods:
        for s in clust.SEEDS:
            coarse, fine = arr = np.stack([parts[m, s, l] for l in (0, 1)])
            h = np.mean([np.bincount(coarse[fine == c]).max()/(fine == c).sum() >= .9
                         for c in np.unique(fine)])
            name = {"U": "M1", "R": "M2"}.get(m)
            print("H90", tag, m, s, h, reference(tag)["nest"].get(f"{name}|{s}"))
            share(f"{tag}{m}{s}", arr)
            np.savez_compressed(f"labels/{tag}{m}{s}.npz", labels=arr)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        tag, methods = sys.argv[1:]
        recover(tag, methods)

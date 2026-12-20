"""Hierarchy test fixed in PROTOCOL5.md. usage: clust5.py D|E|F|selftest"""
import sys, json, pathlib, time
import numpy as np
from sklearn.metrics import normalized_mutual_info_score as NMI
H = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(H)); O = H / "out"
import flowfast, chunks
from clust import matched
chunks.CHUNKS.update({"D": ["Combinatorics", "LinearAlgebra"], "E": ["MeasureTheory", "Dynamics", "InformationTheory"], "F": ["Order"]})
SEEDS = range(5); NPAIRS = 20000; PAIR_SEED = 5

def weights(n, und, log):
    P = np.array(und); deg = np.bincount(P.ravel(), minlength=n)
    nb = [set() for _ in range(n)]
    for a, b in und: nb[a].add(b); nb[b].add(a)
    W = {"U": np.ones(len(und))}
    _, l2 = flowfast.evolve(n, und, 2, log=log); W["R"] = np.exp(-l2 ** 2)
    _, l1 = flowfast.evolve(n, und, 1); W["K"] = np.exp(-l1 ** 2)
    W["J"] = np.array([len(nb[a] & nb[b]) / len(nb[a] | nb[b]) for a, b in und]) + .01
    W["G"] = 1 / np.sqrt(deg[P[:, 0]] * deg[P[:, 1]])
    return W

def coarse(n, und, w, fine, target, seed):
    """Leiden on the graph of fine clusters (weight = sum of edge weights between them, self-loops inside), matched to target."""
    agg = {}
    for (a, b), x in zip(und, w):
        k = (min(fine[a], fine[b]), max(fine[a], fine[b])); agg[k] = agg.get(k, 0.) + x
    keys = sorted(agg); m = matched(fine.max() + 1, keys, [agg[k] for k in keys], target, seed)
    return m[fine]

def pairs(lab):
    rng = np.random.default_rng(PAIR_SEED); cls, inv = np.unique(lab, return_inverse=True)
    mem = [np.flatnonzero(inv == c) for c in range(len(cls))]; sz = np.array([len(x) for x in mem], float)
    p = sz * (sz - 1); p /= p.sum(); out = []
    for c in rng.choice(len(cls), NPAIRS, p=p):
        i, j = rng.choice(mem[c], 2, replace=False); out.append((i, j))
    return np.array(out), inv

def purity(P, inv, fine, top):
    """Dendrogram purity of the tree vertices -> fine -> top -> root."""
    n = len(inv); res = []
    for i, j in P:
        if fine[i] == fine[j]: c = fine == fine[i]
        elif top[i] == top[j]: c = top == top[i]
        else: c = np.ones(n, bool)
        res.append((inv[c] == inv[i]).mean())
    return float(np.mean(res))

def nest(fine, top):
    return float(np.mean([np.bincount(top[fine == c]).max() / (fine == c).sum() >= .9 for c in np.unique(fine)]))

def entropy(m):
    p = np.bincount(m) / len(m); p = p[p > 0]; return float(-(p * np.log(p)).sum() / np.log(len(p))) if len(p) > 1 else 1.

def run(names, A, lab, tag, log=print):
    t0 = time.time(); n = len(names); und = sorted({(min(e), max(e)) for e in A})
    ref = [np.array([l[k] for l in lab]) for k in range(3)]; targets = [len(set(r)) for r in ref]
    log(tag, "n", n, "edges", len(und), "targets", targets)
    W = weights(n, und, log=lambda *a: log(tag, *a)); log(tag, "weights done", round(time.time() - t0))
    PP = {lev: pairs(ref[lev]) for lev in (1, 2)}
    R = dict(tag=tag, n=n, edges=len(und), targets=targets, nest={}, dp2={}, dp3={}, nmi2={}, nmi3={}, ent2={}, ent3={}, k2={}, k3={})
    for name, w in W.items():
        wl = w.tolist()
        for s in SEEDS:
            p3 = matched(n, und, wl, targets[2], s); p2 = matched(n, und, wl, targets[1], s); top = coarse(n, und, w, p3, targets[1], s)
            key = f"{name}|{s}"
            R["nest"][key] = nest(p3, p2); R["nmi2"][key] = NMI(ref[1], p2); R["nmi3"][key] = NMI(ref[2], p3)
            R["ent2"][key] = entropy(p2); R["ent3"][key] = entropy(p3); R["k2"][key] = int(p2.max() + 1); R["k3"][key] = int(p3.max() + 1)
            R["dp2"][key] = purity(*PP[1], p3, top); R["dp3"][key] = purity(*PP[2], p3, top)
        log(tag, name, "nest", round(np.mean([R["nest"][f"{name}|{s}"] for s in SEEDS]), 3), "dp2", round(np.mean([R["dp2"][f"{name}|{s}"] for s in SEEDS]), 4), round(time.time() - t0))
    R["sec"] = round(time.time() - t0); return R

if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        from cores import section
        import pickle; meta, _ = pickle.load(open(H / "data/explicit.pkl", "rb"))
        names, A, _ = section("Mathlib.SetTheory.Ordinal")
        lab = [tuple(".".join((meta[x][0] or "").split(".")[1:k + 2]) for k in range(1, 4)) for x in names]
        SEEDS = range(2)
        print(json.dumps({k: v for k, v in run(names, A, lab, "selftest").items() if k in ("nest", "dp2", "targets", "sec")}, default=float))
    else:
        names, A, lab = chunks.chunk(sys.argv[1]); R = run(names, A, lab, sys.argv[1], log=lambda *a: print(*a, flush=True))
        json.dump(R, open(O / f"clust5_{sys.argv[1]}.json", "w"))

"""Clustering test fixed in PROTOCOL4.md. usage: clust.py A|B|C|selftest"""
import sys, json, pathlib, time
import numpy as np, igraph as ig, leidenalg as la
from scipy.sparse import csr_matrix, identity
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from sklearn.metrics import normalized_mutual_info_score as NMI, adjusted_rand_score as ARI
H = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(H)); O = H / "out"
import flowfast
SEEDS = range(5); ALPHA = .85; OVER = .5; HIDE_SEED = 20261219

def leiden(n, und, w, gamma, seed):
    g = ig.Graph(n=n, edges=und)
    p = la.find_partition(g, la.RBConfigurationVertexPartition, weights=w, resolution_parameter=gamma, seed=seed, n_iterations=-1)
    return np.array(p.membership)

def matched(n, und, w, target, seed):
    """Resolution by bisection on log gamma; the partition whose cluster count is closest to target (ties: smaller gamma)."""
    lo, hi, best = -6., 2., None
    for _ in range(30):
        mid = (lo + hi) / 2; m = leiden(n, und, w, 10 ** mid, seed); k = m.max() + 1
        key = (abs(k - target), mid)
        if best is None or key < best[0]: best = (key, m)
        if k == target: break
        lo, hi = (mid, hi) if k < target else (lo, mid)
    return best[1]

def ppr_solver(n, und, w):
    i, j = np.array(und).T; W = csr_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(n, n))
    P = csr_matrix(W.multiply(1 / np.asarray(W.sum(1)).ravel()[:, None]))
    lu = splu((identity(n) - ALPHA * P.T).tocsc())
    return lambda S: lu.solve((1 - ALPHA) * S)  # S: n x K restart distributions, columns sum to 1

def cores(m, T):
    """F_j: vertices of cluster j that are used inside j and use nothing inside j; the whole cluster if j has no inner arrows."""
    src, dst = T.nonzero(); inner = m[src] == m[dst]
    used = np.zeros(len(m), bool); uses = np.zeros(len(m), bool)
    used[dst[inner]] = True; uses[src[inner]] = True
    F = []
    for j in range(m.max() + 1):
        c = m == j; f = c & used & ~uses
        F.append(np.flatnonzero(f if f.any() else c))
    return F

def nebula(m, T, solve):
    F = cores(m, T); S = np.zeros((len(m), len(F)))
    for j, f in enumerate(F): S[f, j] = 1 / len(f)
    pi = solve(S)
    hard = pi.argmax(1); over = pi >= OVER * pi.max(1, keepdims=True)
    return pi, hard, over

def onmi(X, Y):
    """Overlapping NMI, McDaid-Kelly-Hurley max normalisation. X, Y: boolean n x K, n x L."""
    n = X.shape[0]; X = X[:, X.any(0)].astype(float); Y = Y[:, Y.any(0)].astype(float)
    h = lambda w: np.where(w > 0, -w * np.log2(np.maximum(w, 1e-300) / n), 0.)
    def cond(A, B):
        d = A.T @ B; sa = A.sum(0)[:, None]; sb = B.sum(0)[None, :]
        a = n - sa - sb + d; b = sb - d; c = sa - d
        ok = h(a) + h(d) >= h(b) + h(c)
        Hab = h(a) + h(b) + h(c) + h(d) - h(b + d) - h(a + c)
        HA = h(A.sum(0)) + h(n - A.sum(0))
        Hc = np.where(ok, Hab, np.inf).min(1); Hc = np.where(np.isfinite(Hc), Hc, HA)
        return Hc.sum(), HA.sum()
    hxy, hx = cond(X, Y); hyx, hy = cond(Y, X)
    return .5 * (hx - hxy + hy - hyx) / max(hx, hy) if max(hx, hy) > 0 else 1.

def onehot(lab):
    _, inv = np.unique(lab, return_inverse=True); M = np.zeros((len(lab), inv.max() + 1), bool); M[np.arange(len(lab)), inv] = True; return M

def ranks(scores_fn, tests, T, n):
    out = []
    for x, y in tests:
        v = np.round(scores_fn(x), 13); S = np.r_[x, T[x].indices]; ok = np.ones(n, bool); ok[S] = False
        out.append(1 / (1 + (v[ok] > v[y]).sum() + ((v[ok] == v[y]).sum() - 1) / 2))
    return np.array(out)

def run(names, A, lab, tag, steps_main=2, steps_extra=10, log=print):
    t0 = time.time()
    rng = np.random.default_rng(HIDE_SEED); hid = set(rng.choice(len(A), len(A) // 10, replace=False).tolist())
    tr = [e for k, e in enumerate(A) if k not in hid]; te = [A[k] for k in sorted(hid)]
    n0 = len(names); und0 = sorted({(min(e), max(e)) for e in tr})
    i, j = np.array(und0).T; _, comp = connected_components(csr_matrix((np.ones(len(i)), (i, j)), shape=(n0, n0)), directed=False)
    keep = comp == np.bincount(comp).argmax(); new = -np.ones(n0, int); new[keep] = np.arange(keep.sum()); n = int(keep.sum())
    tr = [(new[a], new[b]) for a, b in tr if keep[a] and keep[b]]; te = [(new[a], new[b]) for a, b in te if keep[a] and keep[b]]
    lab = [l for l, k in zip(lab, keep) if k]; und = sorted({(min(e), max(e)) for e in tr})
    T = csr_matrix((np.ones(len(tr)), tuple(np.array(tr).T)), shape=(n, n)); T.data[:] = 1
    use = np.asarray(T.sum(0)).ravel(); lp = np.log1p(use)
    R = dict(tag=tag, n_before=n0, n=n, dropped=n0 - n, edges=len(und), hidden_tests=len(te))
    log(tag, "n", n, "dropped", n0 - n, "edges", len(und), "tests", len(te))
    L = {0: np.ones(len(und))}
    for st in (steps_main, steps_extra):
        _, L[st] = flowfast.evolve(n, und, st, log=lambda *a: log(tag, *a)); log(tag, "flow", st, "done", round(time.time() - t0))
    ref = [np.array([l[k] for l in lab]) for k in range(3)]; targets = [len(set(r)) for r in ref]
    R["targets"] = targets; R["nmi"] = {}; R["ari"] = {}; R["onmi"] = {}; R["shared"] = {}; R["nest"] = {}
    parts = {}
    for st in (0, steps_main, steps_extra):
        w = np.exp(-L[st] ** 2); solve = ppr_solver(n, und, w)
        lv = range(3) if st != steps_extra else [1]
        for lev in lv:
            for s in SEEDS:
                m = matched(n, und, w.tolist(), targets[lev], s); pi, hard, over = nebula(m, T, solve)
                base = "M1" if st == 0 else ("M2" if st == steps_main else "M2_10")
                neb = {"M1": "M3", "M2": "M4", "M2_10": "M4_10"}[base]
                for name, part in ((base, m), (neb, hard)):
                    key = f"{name}|{lev + 1}|{s}"
                    R["nmi"][key] = NMI(ref[lev], part); R["ari"][key] = ARI(ref[lev], part)
                    R["onmi"][key] = onmi(onehot(part), onehot(ref[lev])); parts[name, lev, s] = part
                key = f"{neb}_over|{lev + 1}|{s}"
                R["onmi"][key] = onmi(over, onehot(ref[lev])); R["shared"][key] = float((over.sum(1) > 1).mean())
                if st == 0 and lev == 1:
                    rp = np.random.default_rng(s).permutation(m); R["nmi"][f"random|2|{s}"] = NMI(ref[1], rp)
                if lev == 1 and s == 0 and st != steps_extra:
                    log(tag, base, "clusters", m.max() + 1, "nmi", round(R["nmi"][f"{base}|2|0"], 4), neb, round(R["nmi"][f"{neb}|2|0"], 4), round(time.time() - t0))
                    p = pi / pi.sum(1, keepdims=True)
                    R.setdefault("mrr", {})
                    sc = {base: lambda x, m=m: (m == m[x]) * lp, neb: lambda x, h=hard: (h == h[x]) * lp,
                          neb + "_over": lambda x, p=p: (p @ p[x]) * lp}
                    for k, f in sc.items(): R["mrr"][k] = ranks(f, te, T, n).tolist()
            if st == 0 and lev == 1:
                # flat reference without clusters: PPR from S times ln(1+u); popularity
                def flat(x):
                    S = np.zeros((n, 1)); idx = np.r_[x, T[x].indices]; S[idx, 0] = 1 / len(idx); return solve(S)[:, 0] * lp
                R["mrr"]["flat_ppr_pop"] = ranks(flat, te, T, n).tolist(); R["mrr"]["popularity"] = ranks(lambda x: use, te, T, n).tolist()
    for name in ("M1", "M2", "M3", "M4"):
        for s in SEEDS:
            a, b = parts[name, 2, s], parts[name, 1, s]  # level-3-count clusters inside level-2-count clusters
            share = [np.bincount(b[a == c]).max() / (a == c).sum() >= .9 for c in np.unique(a)]
            R["nest"][f"{name}|{s}"] = float(np.mean(share))
    R["sec"] = round(time.time() - t0)
    return R

if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        from cores import section
        X = np.eye(4, dtype=bool)[[0, 0, 1, 1, 2, 2, 3, 3]]; assert abs(onmi(X, X) - 1) < 1e-12
        names, A, _ = section("Mathlib.Combinatorics.Matroid")
        import pickle; meta, _ = pickle.load(open(H / "data/explicit.pkl", "rb"))
        lab = [tuple(".".join((meta[x][0] or "").split(".")[1:k + 2]) for k in range(1, 4)) for x in names]
        R = run(names, A, lab, "selftest", steps_main=2, steps_extra=3)
        print({k: (round(np.mean(v), 4) if isinstance(v, list) else v) for k, v in R.items() if k not in ("nmi", "ari", "onmi", "shared", "nest", "mrr")})
        print({k: round(np.mean(v), 4) for k, v in R["mrr"].items()})
        print({k: round(v, 3) for k, v in R["nmi"].items() if k.endswith("|0")})
    else:
        from chunks import chunk
        names, A, lab = chunk(sys.argv[1]); R = run(names, A, lab, sys.argv[1], log=lambda *a: print(*a, flush=True))
        json.dump(R, open(O / f"clust_{sys.argv[1]}.json", "w"))

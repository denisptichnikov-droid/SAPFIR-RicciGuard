"""Criteria of PROTOCOL4.md from out/clust_{A,B,C}.json."""
import json, pathlib, sys, numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); from chunks import chunk
def sources(c):
    """Theorem x of each hidden test, same selection and component as clust.run, for the bootstrap over theorems."""
    names, A, _ = chunk(c); rng = np.random.default_rng(20261219); hid = set(rng.choice(len(A), len(A) // 10, replace=False).tolist())
    tr = [e for k, e in enumerate(A) if k not in hid]; te = [A[k] for k in sorted(hid)]; n0 = len(names)
    i, j = np.array(sorted({(min(e), max(e)) for e in tr})).T
    _, comp = connected_components(csr_matrix((np.ones(len(i)), (i, j)), shape=(n0, n0)), directed=False); keep = comp == np.bincount(comp).argmax()
    return np.array([a for a, b in te if keep[a] and keep[b]])
O = pathlib.Path(__file__).resolve().parent / "out"
R = {c: json.load(open(O / f"clust_{c}.json")) for c in "ABC"}
S = range(5)
def diffs(r, a, b, lev=2, key="nmi"): return np.array([r[key][f"{a}|{lev}|{s}"] - r[key][f"{b}|{lev}|{s}"] for s in S])
def passes(d): return d.mean() > 0 and d.mean() > 2 * d.std(ddof=1) / np.sqrt(len(d))
out = {}
for c, r in R.items():
    print(f"## {c}: n {r['n']} (dropped {r['dropped']}), edges {r['edges']}, tests {r['hidden_tests']}, classes {r['targets']}, sec {r['sec']}")
    for lev in (1, 2, 3):
        row = {m: np.mean([r['nmi'][f'{m}|{lev}|{s}'] for s in S]) for m in ("M1", "M2", "M3", "M4")}
        print(f"  NMI level {lev}:", {m: round(v, 4) for m, v in row.items()},
              "random" if lev == 2 else "", round(np.mean([r['nmi'][f'random|2|{s}'] for s in S]), 4) if lev == 2 else "")
    print("  flow 10 steps, level 2:", {m: round(np.mean([r['nmi'][f'{m}|2|{s}'] for s in S]), 4) for m in ("M2_10", "M4_10")})
    print("  ARI level 2:", {m: round(np.mean([r['ari'][f'{m}|2|{s}'] for s in S]), 4) for m in ("M1", "M2", "M3", "M4")})
    print("  ONMI level 2:", {m: round(np.mean([r['onmi'][f'{m}|2|{s}'] for s in S]), 4) for m in ("M1", "M2", "M3", "M4", "M3_over", "M4_over")},
          "shared", {m: round(np.mean([r['shared'][f'{m}|2|{s}'] for s in S]), 3) for m in ("M3_over", "M4_over")})
    print("  nesting:", {m: round(np.mean([r['nest'][f'{m}|{s}'] for s in S]), 3) for m in ("M1", "M2", "M3", "M4")})
    for name, a, b in (("H1 M2-M1", "M2", "M1"), ("H2 M3-M1", "M3", "M1"), ("H2 M4-M2", "M4", "M2")):
        d = diffs(r, a, b); out.setdefault(name, []).append(passes(d))
        print(f"  {name}: {d.mean():+.4f} ± {d.std(ddof=1)/np.sqrt(5):.4f}", "pass" if passes(d) else "fail")
    m = {k: np.array(v) for k, v in r["mrr"].items()}
    print("  MRR:", {k: round(v.mean(), 4) for k, v in m.items()})
    d = m["M4_over"] - m["M1"]; xs = sources(c); assert len(xs) == len(d)
    ux, inv = np.unique(xs, return_inverse=True); cnt = np.bincount(inv); z0 = np.bincount(inv, d)
    idx = np.random.default_rng(9).integers(0, len(ux), (3000, len(ux))); bs = z0[idx].sum(1) / cnt[idx].sum(1)
    lo, hi = np.quantile(bs, [.025, .975]); out.setdefault("H3 M4over-M1", []).append(lo > 0)
    print(f"  H3 MRR M4_over - M1: {d.mean():+.4f} [{lo:+.4f}; {hi:+.4f}]")
print("## criteria (all three chunks needed):", {k: (sum(v), "PASS" if all(v) else "FAIL") for k, v in out.items()})

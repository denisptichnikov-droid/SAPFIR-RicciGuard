"""Criteria of PROTOCOL5.md from out/clust5_{D,E,F}.json."""
import json, pathlib, numpy as np
O = pathlib.Path(__file__).resolve().parent / "out"
R = {c: json.load(open(O / f"clust5_{c}.json")) for c in "DEF"}
S = range(5); WS = ("U", "R", "K", "J", "G")
def d(r, m, a, b): return np.array([r[m][f"{a}|{s}"] - r[m][f"{b}|{s}"] for s in S])
def ok(x): return x.mean() > 0 and x.mean() > 2 * x.std(ddof=1) / np.sqrt(len(x))
crit = {}
for c, r in R.items():
    print(f"## {c}: n {r['n']}, edges {r['edges']}, classes {r['targets']}, sec {r['sec']}")
    for m in ("nest", "dp2", "dp3", "nmi2", "nmi3", "ent2", "ent3", "k2", "k3"):
        print(f"  {m}:", {w: round(np.mean([r[m][f'{w}|{s}'] for s in S]), 4) for w in WS})
    for name, m, a, b in (("P1 nest R>U", "nest", "R", "U"), ("P2 nest R>J", "nest", "R", "J"), ("P2 nest R>G", "nest", "R", "G"),
                          ("P3 dp2 R>U", "dp2", "R", "U"), ("P3 dp2 R>J", "dp2", "R", "J"), ("P3 dp2 R>G", "dp2", "R", "G")):
        x = d(r, m, a, b); crit.setdefault(name, []).append(ok(x))
        print(f"  {name}: {x.mean():+.4f} ± {x.std(ddof=1)/np.sqrt(5):.4f}", "pass" if ok(x) else "fail")
print("## per comparison, chunks passed:", {k: sum(v) for k, v in crit.items()})
P = {"P1": crit["P1 nest R>U"], "P2": [a and b for a, b in zip(crit["P2 nest R>J"], crit["P2 nest R>G"])],
     "P3": [a and b and c for a, b, c in zip(crit["P3 dp2 R>U"], crit["P3 dp2 R>J"], crit["P3 dp2 R>G"])]}
print("## criteria (all three chunks):", {k: ("PASS" if all(v) else "FAIL", sum(v)) for k, v in P.items()})

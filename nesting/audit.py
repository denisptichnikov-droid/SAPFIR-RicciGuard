"""Protocol 4 size audit. Inputs are the graphs/ and labels/ artifacts.
Run from the repository root with python nesting/audit.py.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

METHODS = "URKJG"
SEEDS = range(5)
REF = Path(__file__).resolve().parents[1] / "knowledge_cores/mathlib/out"
OUT = Path("nesting/results")


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / (name + ".csv")).open("w", newline="", encoding="utf-8") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def counts(f, c):
    f, c = np.asarray(f, dtype=np.int64), np.asarray(c, dtype=np.int64)
    k = c.max()+1
    return np.bincount(f*k+c, minlength=(f.max()+1)*k).reshape(-1, k)


def pairs(x):
    return int(np.sum(x*(x-1)))  # ordered, distinct


def nesting(f, c):
    table = counts(f, c)
    a, b = table.sum(1), table.sum(0)
    good = 10*table.max(1) >= 9*a
    return a, b, good, table


def expected90(a, b):
    # For threshold > 1/2, different winning parents are disjoint events.
    # Cache identical sizes, ignoring impossible hits.
    x, inv = np.unique(a, return_inverse=True)
    y, freq = np.unique(b, return_counts=True)
    i, j = np.nonzero(y[None, :]*10 >= x[:, None]*9)
    p = hypergeom.sf((9*x[i]+9)//10-1, a.sum(), y[j], x[i])
    return np.bincount(i, weights=p*freq[j], minlength=len(x))[inv]


def alignment(x, y):
    t = counts(x, y)
    a, b = t.sum(1), t.sum(0)
    n = len(x)
    mean = pairs(a)*pairs(b)/(n*(n-1))
    denom = .5*(pairs(a)+pairs(b))-mean
    i, j = np.nonzero(t)
    mi = np.sum(t[i, j]/n * np.log(t[i, j]*n/(a[i]*b[j])))
    def entropy(s):
        p = s[s > 0]/n
        return -np.sum(p*np.log(p))
    h = .5*(entropy(a)+entropy(b))
    return (pairs(t)-mean)/denom if denom else 1., mi/h if h else 1.


def siblings(c, f, parent, child):
    # Same parent, distinct children. This requires agreement across levels.
    assert (counts(child, parent).astype(bool).sum(1) == 1).all()
    joint = np.unique(c*(f.max()+1)+f, return_inverse=True)[1]
    truth = pairs(np.bincount(parent)) - pairs(np.bincount(child))
    pred = pairs(np.bincount(c)) - pairs(np.bincount(joint))
    tp = (pairs(counts(c, parent)) - pairs(counts(c, child))
          - pairs(counts(joint, parent)) + pairs(counts(joint, child)))
    assert 0 <= tp <= min(truth, pred)
    return dict(precision=tp/pred if pred else 0., recall=tp/truth if truth else 0.,
                sibling_f1=2*tp/(pred+truth) if pred+truth else 0.)


def score(c, f, parent, child):
    a, b, good, tab = nesting(f, c)
    expected = expected90(a, b)
    p = pairs(tab)/pairs(a)
    q = pairs(b)/(len(f)*(len(f)-1))
    ari2, nmi2 = alignment(c, parent)
    ari3, nmi3 = alignment(f, child)
    return dict(k2=len(b), k3=len(a), median_fine=np.median(a),
                n_small=int((a < 10).sum()), largest_coarse=b.max()/len(f),
                h90=good.mean(), null90=expected.mean(), excess=(good-expected).mean(),
                h10=good[a >= 10].mean(), h50=good[a >= 50].mean(),
                vertex90=a[good].sum()/a.sum(), pair=p, chance_pair=q,
                adj_pair=(p-q)/(1-q), ari2=ari2, ari3=ari3, nmi2=nmi2, nmi3=nmi3,
                fine_to_true_parent=nesting(f, parent)[2].mean(),
                true_child_to_coarse=nesting(child, c)[2].mean(),
                **siblings(c, f, parent, child))


def strata(c, f, design):
    a, b, good, t = nesting(f, c)
    if design == "fine_exact":
        return a, good.astype(float)
    if design == "fine_exact_10":
        return a[a >= 10], good[a >= 10].astype(float)
    # Choose a vertex, then a different member of its fine cluster.
    # Stratify by both cluster sizes of that vertex. No dominant-parent selection.
    keep = a[f] > 1
    i, j = f[keep], c[keep]
    x, y = a[i], b[j]
    v = (t[i, j]-1)/(x-1)
    if design == "joint_exact":
        return x*(len(c)+1)+y, v
    if design == "joint_bins":
        return (np.floor(np.log2(x))*32+np.floor(np.log2(y))).astype(int), v
    raise ValueError(design)


def matched(left, right, design):
    # Equal weight in both arms in each stratum, at most its smaller count.
    def pool(data):
        return tuple(np.concatenate(v) for v in zip(*(strata(c, f, design) for c, f in data)))
    x, vx = pool(left)
    y, vy = pool(right)
    _, inv = np.unique(np.r_[x, y], return_inverse=True)
    i, j = inv[:len(x)], inv[len(x):]
    k = inv.max()+1
    n, m = np.bincount(i, minlength=k), np.bincount(j, minlength=k)
    mass = np.minimum(n, m)
    def avg(a, v, h):
        means = np.bincount(a, weights=v, minlength=k)/np.maximum(h, 1)
        return np.average(means, weights=mass) if mass.sum() else np.nan
    l, r = avg(i, vx, n), avg(j, vy, m)
    return dict(left=l, right=r, delta=r-l, matched_n=mass.sum(),
                cover_left=mass.sum()/len(x), cover_right=mass.sum()/len(y))


def run(graphs="ABC"):
    rows, summary, comparisons, crossed, repro = [], [], [], [], []
    for g in graphs:
        ref = json.loads((REF / f"clust_{g}.json").read_text())
        parent, child = np.load(f"graphs/{g}.npz")["truth"].astype(np.int64)
        parts = {}
        for m in METHODS:
            parts[m] = []
            scores = []
            for s in SEEDS:
                c, f = np.load(f"labels/{g}{m}{s}.npz")["labels"].astype(np.int64)
                assert len(c) == len(f) == len(parent) == ref["n"]
                parts[m].append((c, f))
                values = score(c, f, parent, child)
                scores.append(values)
                rows.append(dict(graph=g, method=m, seed=s, **values))
                if m in "UR":
                    r = {"U": "M1", "R": "M2"}[m]
                    original = dict(h90=ref["nest"][f"{r}|{s}"])
                    for name in ("ari", "nmi"):
                        for level in [2, 3]:
                            original[name+str(level)] = ref[name][f"{r}|{level}|{s}"]
                    repro.append(dict(graph=g, method=m, seed=s,
                                      **{k: values[k]-v for k, v in original.items()}))
            summary.append(dict(graph=g, method=m,
                                **{k: np.mean([r[k] for r in scores]) for k in scores[0]}))
        for m in "UKJG":
            for design in ["fine_exact", "fine_exact_10", "joint_exact", "joint_bins"]:
                comparisons.append(dict(graph=g, baseline=m, method="R", design=design,
                                        **matched(parts[m], parts["R"], design)))
        for first in "UR":
            for second in "UR":
                hs = [nesting(f, c)[2].mean() for i, (_, f) in enumerate(parts[first])
                      for j, (c, _) in enumerate(parts[second]) if i != j]
                crossed.append(dict(graph=g, fine=first, coarse=second, h90=np.mean(hs)))
    for name, result in zip(["per_seed", "means", "matched", "crossed", "reproduction_delta"],
                            [rows, summary, comparisons, crossed, repro]):
        write(name, result)
    for row in summary:
        print(row["graph"], row["method"], *(f"{row[k]:.5f}" for k in
              ["h90", "null90", "vertex90", "adj_pair", "ari2", "ari3", "sibling_f1"]))
    for col in ["h90", "ari2", "ari3", "nmi2", "nmi3"]:
        print(col, "reproduced", sum(abs(x[col]) < 1e-10 for x in repro),
              "of", len(repro), "max abs diff", max(abs(x[col]) for x in repro))


if __name__ == "__main__":
    run()

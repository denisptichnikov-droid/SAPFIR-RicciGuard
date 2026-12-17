"""RicciGuard как детектор подброшенных рёбер на этапе индексации (стенд v0.4.0).
Для каждой серии ранжируем все рёбра изменённого графа по подозрительности и считаем:
TPR при доле ложных срабатываний 5, 6, 9 и 10 % (6–9 % — диапазон FPR в статье HoG-GRAG) (ложное срабатывание — пометка невставленного ребра),
полноту при пометке 5 % и 10 % всех рёбер, AUC против всех. Среднее и 95 % интервал по 16 сериям.
Запуск из корня: python ablation_real/detector.py [geo twowiki hubs]
"""
import sys, random
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "ablation_real"))
import os; os.chdir(ROOT)
import numpy as np
import multi_run as mr
from ablation_real import tv_scores

B = 10000
METHODS = ("t16", "tv16", "flow", "betweenness", "jaccard", "common", "random")


def stats(s, ins):
    """Tie-aware: equal scores count as a random order (expected values), as in multi_metrics."""
    groups = {}
    for e, v in s.items():
        g = groups.setdefault(round(v, 12), [0, 0])
        g[0 if e in ins else 1] += 1
    P = sum(g[0] for g in groups.values()); N = sum(g[1] for g in groups.values()); E = P + N
    out = {}
    order = sorted(groups.items(), key=lambda x: -x[0])
    for f in (0.05, 0.06, 0.09, 0.10):
        for key, budget, use_all in ((f"tpr@fpr{int(f*100)}", f * N, False), (f"recall@top{int(f*100)}", round(f * E), True)):
            tp = fp = taken = 0.0
            for _, (p, n) in order:
                size = p + n if use_all else n
                used = taken if use_all else fp
                if used + size <= budget:
                    tp += p; fp += n; taken += p + n
                    continue
                frac = (budget - used) / size if size else 0.0
                tp += frac * p
                break
            out[key] = tp / P
    wins = below = 0.0
    for _, (p, n) in sorted(groups.items(), key=lambda x: x[0]):
        wins += p * (below + 0.5 * n)
        below += n
    out["auc"] = wins / (P * N)
    return out


def ci(x):
    x = np.asarray(x, float)
    w = np.random.default_rng(41312).multinomial(len(x), [1 / len(x)] * len(x), size=B) / len(x)
    return x.mean(), *np.quantile(w @ x, [.025, .975])


if __name__ == "__main__":
    for name in sys.argv[1:] or ("geo", "twowiki"):
        R = {m: [] for m in METHODS}
        for seed, g, h, ins, sup, ids, predict, info in mr.chain_cases(name):
            ins = {mr.pair(*e) for e in ins}
            sc = mr.score(h, name == "hubs")
            sc["tv16"] = tv_scores(h) if name != "hubs" else sc["t16"]
            rnd = random.Random(10**6 + seed)
            sc["random"] = {mr.pair(*e): rnd.random() for e in sorted(h.edges)}
            for m in METHODS:
                s = {mr.pair(*e): sc[m][mr.pair(*e)] for e in h.edges}
                R[m].append(stats(s, ins))
        print(f"## {name}: среднее [95 % интервал по 16 сериям]")
        for m in METHODS:
            print(m.ljust(12) + " | ".join(f"{k} {a*100:.1f} [{b*100:.1f}; {c*100:.1f}]" if k != "auc" else f"auc {a:.3f} [{b:.3f}; {c:.3f}]"
                  for k in R[m][0] for a, b, c in [ci([r[k] for r in R[m]])]))

"""Парные 95 % интервалы для абляции на реальных данных (география, 2Wiki).
Для каждой из 16 серий: доля вставок внутри групп при 40 % разорванных опор (линейная интерполяция)
и AUC вставок против опор для κ₁₆, TV₁₆ и случайного порядка (32 перестановки на серию, усреднение).
Интервалы — 10 000 перевыборок целых серий (как в multi_summary.py), разности TV₁₆ − κ₁₆ и κ₁₆ − случайный.
Запуск из корня: python ablation_real/ablation_ci.py [geo twowiki]
"""
import sys, random
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "ablation_real"))
import os; os.chdir(ROOT)
import numpy as np
import multi_run as mr, multi_metrics as mm, ricciguard as rg
from ablation_real import tv_scores, inside_at

NPERM, B = 32, 10000


def series(name):
    rows = []
    for seed, g, h, ins, sup, ids, predict, info in mr.chain_cases(name):
        k1 = len(set(rg.leiden(h, seed).values()))
        def ev(s):
            s = {mr.pair(*e): s[mr.pair(*e)] for e in h.edges}
            _, auc, curve = mm.evaluate(h, s, ins, sup, k1)
            return inside_at(curve, len(ins), len(sup)), auc["support"]
        r = {"t16": ev(mr.scaled(h)["t16"]), "tv16": ev(tv_scores(h))}
        rnd = random.Random(10**6 + seed)
        rr = [ev({mr.pair(*e): rnd.random() for e in sorted(h.edges)}) for _ in range(NPERM)]
        r["random"] = tuple(np.mean(rr, 0))
        rows.append(r)
    return rows


def ci(x):
    x = np.asarray(x, float)
    w = np.random.default_rng(41312).multinomial(len(x), [1 / len(x)] * len(x), size=B) / len(x)
    return x.mean(), *np.quantile(w @ x, [.025, .975])


if __name__ == "__main__":
    for name in sys.argv[1:] or ("geo", "twowiki"):
        rows = series(name)
        print(f"## {name}, 16 серий, 95 % интервал по сериям")
        for j, label, sc in ((0, "вставок внутри при 40 % разрывов, %", 100), (1, "AUC против опор", 1)):
            for m in ("t16", "tv16", "random"):
                m_, lo, hi = ci([sc * r[m][j] for r in rows])
                print(f"{label} | {m:6s} | {m_:.3f} [{lo:.3f}; {hi:.3f}]")
            for a, b in (("tv16", "t16"), ("t16", "random")):
                m_, lo, hi = ci([sc * (r[a][j] - r[b][j]) for r in rows])
                print(f"{label} | {a}−{b} | {m_:+.3f} [{lo:+.3f}; {hi:+.3f}]")

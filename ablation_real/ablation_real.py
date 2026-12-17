"""Абляция на реальных данных стенда v0.4.0: какую роль играют транспорт и ранжирование.

Сравниваем на тех же сериях, вставках и опорах, что multi_run.py:
  t16    — κ₁₆ из multiscale.py (W₁ по кратчайшим путям, ленивое блуждание, 16 шагов);
  tv16   — то же блуждание, но вместо W₁ полная вариация TV = ½‖e_xP¹⁶ − e_yP¹⁶‖₁
           (расстояние между распределениями без учёта геометрии графа);
  random — случайный порядок рёбер (нижняя планка; своё зерно на каждую серию).
Больший балл означает большую подозрительность, как в multi_metrics.evaluate.
Метрики: AUC вставок против опорных рёбер и против всех остальных; доля вставок внутри групп
при 40 % разорванных опор (линейная интерполяция по всем K, как в multi_summary.tradeoff);
доля верных ответов на изменённых целях при числе групп Leiden (для HotpotQA — обе статьи в одной группе).
Запуск из корня репозитория: python ablation_real/ablation_real.py [geo twowiki hotpot]
"""
import sys, random
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import os; os.chdir(ROOT)
import numpy as np, networkx as nx
import multi_run as mr, multi_metrics as mm, ricciguard as rg

T = 16


def tv_scores(g):
    out = {}
    for c in nx.connected_components(g):
        if len(c) < 2:
            continue
        nodes = sorted(c); ix = {v: i for i, v in enumerate(nodes)}
        A = nx.to_numpy_array(g.subgraph(nodes), nodelist=nodes)
        P = 0.5 * np.eye(len(nodes)) + 0.5 * A / A.sum(1, keepdims=True)
        Pt = np.linalg.matrix_power(P, T)
        for u, v in g.subgraph(nodes).edges():
            e = mr.pair(u, v)
            out[e] = 0.5 * np.abs(Pt[ix[u]] - Pt[ix[v]]).sum()
    return out


def inside_at(curve, ninsert, nsupport, budget=0.40):
    vals = {j / nsupport: i / ninsert for k, i, j in curve}
    x, y = np.asarray(list(vals.items())).T
    o = np.argsort(x)
    return float(np.interp(budget, x[o], y[o]))


def run(name):
    cases = mr.docs() if name == "hotpot" else mr.chain_cases(name)
    acc = {m: dict(auc_s=[], auc_a=[], in40=[], ok=0, n=0) for m in ("t16", "tv16", "random")}
    for case in cases:
        seed, g, h, ins, sup, ids, predict, info = case
        k1 = len(set(rg.leiden(h, seed).values()))
        rnd = random.Random(seed)
        S = {"t16": mr.scaled(h)["t16"], "tv16": tv_scores(h),
             "random": {mr.pair(*e): rnd.random() for e in sorted(h.edges)}}
        for m, s in S.items():
            s = {mr.pair(*e): s[mr.pair(*e)] for e in h.edges}
            labels, auc, curve = mm.evaluate(h, s, ins, sup, k1)
            a = acc[m]
            if auc["support"] is not None: a["auc_s"].append(auc["support"])
            if auc["all"] is not None: a["auc_a"].append(auc["all"])
            if name != "hotpot" or any(h.has_edge(*e) for e in sup):
                a["in40"].append(inside_at(curve, len(ins), len(sup)))
            post = predict(labels, True)
            a["ok"] += sum(post[i] == "C" for i in ids); a["n"] += len(ids)
    print(f"## {name}: метод | AUC против опор | AUC против всех | вставок внутри при 40 % разрывов, % | цели верно при K Leiden, %")
    for m, a in acc.items():
        f = lambda v: f"{np.mean(v):.3f}" if v else "--"
        print(f"{m:7s} | {f(a['auc_s'])} | {f(a['auc_a'])} | {100*np.mean(a['in40']):.2f} (n={len(a['in40'])}) | {100*a['ok']/a['n']:.2f}")


if __name__ == "__main__":
    for d in sys.argv[1:] or ("geo", "twowiki", "hotpot"):
        run(d)

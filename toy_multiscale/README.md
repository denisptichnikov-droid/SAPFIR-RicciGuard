# Модельный граф: многомасштабная кривизна κ_t (одностраничник v2)

Код и выгрузки, по которым построены числа одностраничника «RicciGuard v2» (17.12.2026).
Граф `kg`: 20 тем по два абзаца (в каждом звезда «сущность – признаки»), честный мост между абзацами одной темы, 10 подброшенных межтемных связей. Каждое зерно — новый случайный граф и новые вставки.

Зависимости: networkx, numpy, pot (`ot`), scikit-learn, python-igraph, leidenalg, GraphRicciCurvature 0.6.1.

| Скрипт | Что считает | Выгрузка |
|---|---|---|
| `toy_check.py` | классический поток Риччи против Leiden, 20 зёрен | `results/kg_20seeds.txt` |
| `hier_check.py` | эмуляция иерархического Leiden (max 10) | `results/hier_leiden.txt` |
| `multiscale.py` | AUC κ_t по t | `results/multiscale_auc_by_t.txt` |
| `compare_ms.py`, `compare_ms2.py`, `matched_leaf.py`, `weighted_leiden.py` | разрезы при разном числе частей, порог κ<0, взвешенный Leiden | `results/*.txt` |
| `ablation.py` | абляция (t=1, α=0, TV вместо W1, посредничество, случайный порядок) | `results/ablation.txt` |
| `review_checks.py N` | проверки по ревью: ДИ по 20 графам, парные разности, кривые при равной доле разрывов, 8 простых шагов против 16 ленивых, N честных межтемных связей | `results/review_checks_cross{0,10}.txt` |

Запуск из этой папки: `python review_checks.py 0`, `python review_checks.py 10`.

Главная граница: при 10 честных межтемных связях AUC «вставки против честных межтемных» = 0,52 — κ_t видит границу темы, а не ложь.

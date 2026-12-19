"""Descriptive breakdowns of the fully paired benchmark, without causal attribution.

Run python diagnostics.py scores results. Hop labels come from the input loader.
An incomplete chain may still contain some reference evidence. Fractions are in
[0,1], except the explicitly signed deltas and percentage-point contributions.
"""
import argparse
from pathlib import Path

import numpy as np
from summarize import COLS, DATASETS, MAIN, METHODS, read_scores, save, validate


def mean(v):
    return float(v.mean()) if v.size else float("nan")


def diagnostics(records):
    hops = {d: {} for d in DATASETS}

    def remember():
        for loc, row in records:
            yield loc, row
            hops[row["dataset"]][int(row["idx"])] = int(row["hops"])

    data = validate(remember())
    packing, conditional, decomposition = [], [], []
    for d in DATASETS:
        labels = np.asarray([hops[d][i] for i in range(len(hops[d]))])
        for level in ["all", *sorted(set(labels.tolist()))]:
            mask = np.ones(len(labels), dtype=bool) if level == "all" else labels == level
            n = int(mask.sum())
            keys = dict(dataset=d, hops=level)

            def column(method, key):
                return data[d, method][mask, COLS.index(key)]

            for m in METHODS:
                complete = column(m, "complete").astype(bool)
                full5 = column(m, "complete5").astype(bool)
                lost = full5 & ~complete
                packing.append(dict(**keys, method=m, n=n,
                                    complete5=int(full5.sum()), packed=int(complete.sum()),
                                    lost=int(lost.sum()), lost_fraction_of_all=mean(lost),
                                    lost_fraction_of_complete5=mean(lost[full5])))
                if m in MAIN:
                    em, f1 = column(m, "em"), column(m, "f1")
                    for tag, subset in [("complete",complete), ("incomplete",~complete)]:
                        conditional.append(dict(**keys, method=m, packed_status=tag,
                                                n=int(subset.sum()), em=mean(em[subset]),
                                                f1=mean(f1[subset])))
            h, r = (column(m, "complete").astype(bool) for m in ("hybrid","rag"))
            he, re = (column(m, "em") for m in ("hybrid","rag"))
            strata = [("both", h & r), ("only_hybrid", h & ~r),
                      ("only_rag", ~h & r), ("neither", ~h & ~r)]
            for tag, subset in strata:
                delta = (he-re)[subset]
                decomposition.append(dict(**keys, packed_status=tag, n=int(subset.sum()),
                                          n_total=n, hybrid_em=mean(he[subset]), rag_em=mean(re[subset]),
                                          wins=int((delta==1).sum()), losses=int((delta==-1).sum()),
                                          net_correct=int(delta.sum()), delta_em=mean(delta),
                                          contribution_pp=100*float(delta.sum())/n))
            assert sum(x["n"] for x in decomposition[-4:]) == n
            assert sum(x["net_correct"] for x in decomposition[-4:]) == int((he-re).sum())
    return packing, conditional, decomposition


def selftest():
    rows = []
    for d in DATASETS:
        for i in range(4):
            for m in METHODS:
                good = i in ((0,1) if m=="hybrid" else (0,2))
                v = dict(dataset=d, method=m, idx=i, n=4, qid=f"test{i}", hops=2+i//2,
                         complete=good, recall=float(good), mrr=float(good),
                         complete5=True, recall5=1., ndcg5=.7,
                         context_tokens=900, used=3, truncated=False)
                if m in MAIN:
                    correct = i in ((0,1,3) if m=="hybrid" else (0,2))
                    v.update(em=correct, f1=1. if correct else .25, prompt_tokens=990,
                             completion_tokens=8)
                rows.append({k:str(vv) for k,vv in v.items()})
    p, c, x = diagnostics(enumerate(reversed(rows)))
    assert len(p)==81 and len(c)==90 and len(x)==36
    assert p[0]["lost"]==2 and p[0]["lost_fraction_of_complete5"]==.5
    incomplete = next(r for r in c if r["method"]=="hybrid" and r["packed_status"]=="incomplete")
    assert incomplete["em"]==.5 and incomplete["f1"]==.625
    assert [r["contribution_pp"] for r in x[:4]] == [0,25,-25,25]
    assert x[6]["n"]==0 and np.isnan(x[6]["delta_em"]) and x[6]["contribution_pp"]==0
    assert x[8]["n_total"]==2 and x[8]["hops"]==3
    print("Diagnostic checks passed")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scores",type=Path,nargs="?")
    parser.add_argument("results",type=Path,nargs="?")
    parser.add_argument("--self-test",action="store_true")
    a = parser.parse_args()
    if a.self_test:
        selftest()
    if a.scores and a.results:
        tables = diagnostics(read_scores(a.scores))
        a.results.mkdir(parents=True,exist_ok=True)
        for name,rows in zip(("packing","conditional","em_decomposition"),tables):
            save(a.results/(name+".csv"), rows)
            print(name,len(rows))
    elif not a.self_test:
        parser.error("Supply scores and results directories")

"""Exact paired binary tests for HotpotQA; no pooling across graph densities."""
import csv
from math import comb
from pathlib import Path


def paired_stats(rows, ids, name):
    lookup = {(r["id"], r["knn"], r["method"]):r for r in rows}
    assert len(lookup)==len(rows)
    for k in ("1","2","3"):
        for method in ("flow_filter","t16_filter"):
            for ref in ("leiden", method.replace("filter","cut")):
                for metric in ("joint","clean","post","separated"):
                    pairs=[(int(lookup[i,k,method][metric]),int(lookup[i,k,ref][metric]))
                           for i in sorted(ids)]
                    wins=pairs.count((1,0))
                    losses=pairs.count((0,1))
                    active=wins+losses
                    p=min(1.,2*sum(comb(active,i) for i in range(min(wins,losses)+1))/2**active)
                    yield dict(panel=name,knn=k,method=method,ref=ref,metric=metric,
                               n=len(ids),wins=wins,ties=len(ids)-active,losses=losses,
                               delta_pp=f"{(wins-losses)*100/len(ids):.6f}",p_two_sided=f"{p:.6f}")


if __name__=="__main__":
    with Path("results/hotpot_filter/runs.csv").open("r",encoding="utf-8",newline="") as src:
        rows=list(csv.DictReader(src))
    all_ids={r["id"] for r in rows}
    subset=set(Path("data/ms_hotpot/ids.txt").read_text(encoding="utf-8").splitlines())
    assert len(all_ids)==106 and len(subset)==83 and subset<all_ids
    out=list(paired_stats(rows,all_ids,"all"))+list(paired_stats(rows,subset,"ms_overlap"))
    with Path("results/hotpot_filter/summary.csv").open("r",encoding="utf-8",newline="") as src:
        saved={(r["panel"],r["knn"],r["method"],r["reference"],r["metric"]): r
               for r in csv.DictReader(src)}
    for r in out:
        k=tuple(r[t] for t in ("panel","knn","method","ref","metric"))
        assert r["delta_pp"]==saved[k]["delta_pp"]
    with Path(__file__).with_name("hotpot_paired.csv").open("w",encoding="utf-8",newline="") as dest:
        writer=csv.DictWriter(dest,out[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)

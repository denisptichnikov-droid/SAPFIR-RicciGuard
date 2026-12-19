"""Audit retrieved evidence and auxiliary compute, then package anonymous scores."""
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
import zipfile

from summarize import DATASETS, read_scores, save, validate


def audit(scores, independent, results, log_archive=False):
    validate(read_scores(scores))
    def key(r):
        return r["dataset"],r["method"],r["qid"]
    metrics=("complete","recall","mrr","complete5","recall5","ndcg5","used","context_tokens","truncated")
    lookup={key(row):[row[k] for k in metrics] for _,row in read_scores(scores)
            if row["method"] not in ("hippo","linear")}
    for loc, row in read_scores(independent):
        if lookup.pop(key(row))!=[row[k] for k in metrics]:
            raise ValueError(f"{loc} rerun alignment mismatch")
    assert not lookup
    print("Independent retrieval pass matched every graph and dense retrieval row")
    out = []
    cost_fields = ("recognition_calls","recognition_input_tokens","recognition_output_tokens",
                   "recognition_missing_header","recognition_limit_hits","parse_warnings",
                   "recognition_seconds","ppr_seconds","dense_fallback_count")
    index_fields = ("graph_nodes","graph_edges","facts","entities")
    for d in DATASETS:
        costs = [json.loads(p.read_bytes()) for p in sorted(scores.glob(f"cost-{d}-*.json"))]
        counts = {k:sum(r[k] for r in costs) for k in cost_fields}
        n = sum(r["dataset"]==d and r["method"]=="hippo" for _,r in read_scores(scores))
        assert n==counts["recognition_calls"]
        assert all(len({r[k] for r in costs})==1 for k in index_fields)
        out.append(dict(dataset=d,**{k:costs[0][k] for k in index_fields},**counts,
                        dense_fallback_rate=counts["dense_fallback_count"]/n))
    results.mkdir(exist_ok=True,parents=True)
    save(results/"hippo_costs.csv",out)
    with zipfile.ZipFile("paired_scores.zip","w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for path in sorted(scores.iterdir()):
            if path.name.startswith(("scores-","cost-")):
                info=zipfile.ZipInfo(path.name)
                z.writestr(info,path.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    for path in [*sorted(results.glob("*.csv")),Path("paired_scores.zip")]:
        b=path.read_bytes()
        print("DIGEST",path.name,len(b),hashlib.sha256(b).hexdigest())
        if path.suffix==".csv" or log_archive:
            data=base64.b64encode(b).decode("ascii")
            for off in range(0,len(data),3000):
                print("DATA64",path.name,off,data[off:off+3000])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--scores",type=Path,default=Path("scores"))
    p.add_argument("--independent",type=Path,default=Path("independent"))
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--log-archive",action="store_true")
    audit(**vars(p.parse_args()))

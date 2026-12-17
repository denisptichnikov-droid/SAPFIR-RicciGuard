"""Verify the frozen review snapshot against a complete reproduction."""
from pathlib import Path
import csv
import math
import sys

root = Path(__file__).resolve().parent
result = Path(sys.argv[1]) if len(sys.argv)>1 else root/"results"/"multiscale"
snap = root/"snapshot"


def rows(folder, name):
    with (folder/name).open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def index(name, *keys):
    data = rows(result,name+".csv")
    values = {tuple(r[k] for k in keys):r for r in data}
    assert len(values)==len(data)
    return values


def compare(x,y,tol,key):
    if not math.isclose(float(x),float(y),abs_tol=tol,rel_tol=0.):
        errors.append((key,x,y))


answers=index("answers","dataset","method","metric")
aucs=index("auc","dataset","method","negative")
budget=index("at40","dataset","method","interpolation")
expected = rows(snap,"metrics.csv")
assert len(expected)==44
errors=[]
for ref in expected:
    d,m=ref["dataset"],ref["method"]
    for field,metric,col in [
            ("target_correct","target","numerator"),("n","target","denominator"),
            ("joint_pre_correct","loss","denominator"),("lost","loss","numerator"),
            ("target_pct","target","value"),("loss_pct","loss","value"),
            ("all_clean_pct","clean","value"),("inside_pct","passed","value"),
            ("support_broken_pct","broken","value")]:
        compare(answers[d,m,metric][col],ref[field],.005001,(d,m,field))
    if m!="leiden":
        for key in ("support","all"):
            compare(aucs[d,m,key]["value"],ref["auc_"+key],.000501,(d,m,key))
        for key in ("linear","step"):
            compare(budget[d,m,key]["inside"],ref["inside40_"+key+"_pct"],.005001,(d,m,key))
intervals=rows(snap,"paired_t16.csv")
assert len(intervals)==20
for ref in intervals:
    d,k=ref["dataset"],ref["metric"]
    if k=="inside_40":
        row=budget[d,"t16","linear"]
    elif k.startswith("auc_"):
        row=aucs[d,"t16",k[4:]]
    else:
        row=answers[d,"t16",k]
    for v in ("delta","lo","hi"):
        field="delta_vs_betw" if k=="inside_40" and v=="delta" else v
        compare(row[field],ref[v],.000051,(d,k,v))

print("Checked",len(expected),"method rows and",len(intervals),"paired intervals.")
if errors:
    for item in errors:
        print("Mismatch",item)
    raise SystemExit(f"{len(errors)} mismatches. Inspect platform-specific differences before updating reference tables.")
print("All rounded reference values reproduced.")

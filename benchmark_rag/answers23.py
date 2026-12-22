"""Audit generated answers against the exact two registered retrieval methods."""
import argparse
import csv
from pathlib import Path
import numpy as np
from summary23 import sets,intervals,PRIMARY,OLD,write,emit

IDS=["new23","old23"]
FIELDS=["em","f1","completion_tokens","prompt_tokens"]
def pack(folder,d,dest):
    ordinals=[list(d["names"]).index(m) for m in (PRIMARY,OLD)]
    data=np.full((2822,2,len(FIELDS)),np.nan)
    for path in sorted(folder.rglob("scores*.csv")):
        with path.open(newline="") as f:
            for r in csv.DictReader(f):
                part=path.parent.name.split("-")[1]
                assert part in ("A","B") and int(r["n"])==1411 and 0<=int(r["idx"])<1411
                k=int(r["idx"])+1411*int(part=="B")
                m=IDS.index(r["method"])
                assert np.isnan(data[k,m,0]) and r["qid"]==d["qid"][k]
                assert int(r["hops"])==int(d["hops"][k])
                ref=d["x"][:,ordinals[m],k]
                assert all(abs(ref[j]-float(r[col]))<1.e-10 for j,col in enumerate(("complete","recall","complete5")))
                assert int(r["used"])-int(r["truncated"])==ref[5] and int(r["used"])<=5
                assert int(r["context_tokens"])==ref[6]<=1024
                assert 0<=int(r["completion_tokens"])<=32
                assert int(r["em"]) in (0,1) and 0<=float(r["f1"])<=1
                data[k,m]=[float(r[f]) for f in FIELDS]
    assert np.isfinite(data).all()
    np.savez_compressed(dest,qid=d["qid"],scores=data,methods=[PRIMARY,OLD],fields=FIELDS)
    print("MATCHED23",len(data)*2)

def score(d,path,out):
    z=np.load(path)
    assert np.array_equal(d["qid"],z["qid"])
    assert list(z["methods"])==[PRIMARY,OLD] and list(z["fields"])==FIELDS
    selected=[list(d["names"]).index(m) for m in z["methods"]]
    diff=d["x"][0,selected[0]]-d["x"][0,selected[1]]
    rows=[];stat=[]
    for key,mask in list(sets(d))+[("gain",diff>0),("loss",diff<0),("tie",diff==0)]:
        v=z["scores"][mask]
        n=len(v)
        if not n:continue
        for i,m in enumerate(z["methods"]):
            rows.append(dict(subset=key,method=m,n=n,**dict(zip(FIELDS,v[:,i].mean(0)))))
        dif=v[:,0,:2]-v[:,1,:2]
        ci,g,big=intervals(dif,d["component"][mask])
        qi=intervals(dif,np.arange(n))[0]
        for j in range(2):
            x=dif[:,j]
            stat.append(dict(subset=key,metric=FIELDS[j],n=n,delta=x.mean(),group_lo=ci[0,j],
                group_hi=ci[1,j],question_lo=qi[0,j],question_hi=qi[1,j],wins=int(sum(x>0)),
                losses=int(sum(x<0)),ties=int(sum(x==0)),groups=g,largest=big))
            if key=="both":print("QA23",stat[-1])
    out.mkdir(exist_ok=True,parents=True)
    write(out/"answers23.csv",rows)
    write(out/"qa_paired23.csv",stat)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path)
    p.add_argument("--study",type=Path,default=Path("study23.npz"))
    p.add_argument("--path",type=Path,default=Path("qa23.npz"))
    p.add_argument("--out",type=Path,default=Path("tables"))
    p.add_argument("--emit",action="store_true")
    args=p.parse_args()
    d=dict(np.load(args.study))
    if args.folder:pack(args.folder,d,args.path)
    score(d,args.path,args.out)
    if args.emit:
        emit(args.path)
        for f in sorted(args.out.glob("*23.csv")):emit(f)

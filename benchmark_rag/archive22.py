"""Lossless compact paired retrieval archive, also readable without network."""
from pathlib import Path
import numpy as np
from paired22 import read,validate,IDENTITY,COLS,DATASETS,summarize,write
from emit22 import emit
import argparse

EXPECTED={"2wikimultihopqa":1600,"musique":1411}

def package(folder,path,methods):
    data=validate(read(folder),methods,EXPECTED)
    qids={d:set() for d in DATASETS}
    pool={}
    for _,r in read(folder):
        d=r["dataset"]
        qids[d].add(r["qid"])
        assert pool.setdefault((d,r["qid"]),int(r["pool_complete"]))==int(r["pool_complete"])
    x=dict(methods=np.array(methods),cols=np.array(COLS))
    for d in DATASETS:
        meta,values=data[d]
        x[d+"_qid"]=np.array(sorted(qids[d]))
        x[d+"_pool"]=np.array([pool[d,q] for q in sorted(qids[d])],dtype=np.uint8)
        x[d+"_values"]=values.transpose(2,1,0).copy()
        for k in IDENTITY:
            x[d+"_"+k]=meta[k]
    np.savez_compressed(path,**x)

def unpack(path):
    z=np.load(path,allow_pickle=False)
    assert list(z["cols"])==list(COLS)
    data={}
    for d in DATASETS:
        assert len(set(z[d+"_qid"]))==EXPECTED[d]
        meta={k:z[d+"_"+k] for k in IDENTITY}
        values=z[d+"_values"].transpose(2,1,0).copy()
        data[d]=(meta,values)
    return list(map(str,z["methods"])),data

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path)
    p.add_argument("--path",type=Path,default=Path("retrieval.npz"))
    p.add_argument("--out",type=Path,default=Path("tables"))
    p.add_argument("--methods",nargs="+")
    p.add_argument("--emit",action="store_true")
    a=p.parse_args()
    if a.folder:
        package(a.folder,a.path,a.methods)
    methods,data=unpack(a.path)
    if a.folder:
        direct=validate(read(a.folder),methods,EXPECTED)
        for d in DATASETS:
            assert np.array_equal(data[d][1],direct[d][1])
            assert all(np.array_equal(data[d][0][k],direct[d][0][k]) for k in IDENTITY)
    a.out.mkdir(exist_ok=True,parents=True)
    for name,tab in zip(("summary","contrasts","diagnostics"),summarize(data,methods)):
        path=a.out/(name+".csv")
        write(path,tab)
        if a.emit:emit(path)
        if name=="contrasts":
            for r in tab:
                if r["primary"] and r["metric"]=="complete":
                    print("RESULT",r["dataset"],r["target"],r["control"],r["delta"],r["group_lo"],r["group_hi"])
    if a.emit:emit(a.path)

if __name__=="__main__":
    main()

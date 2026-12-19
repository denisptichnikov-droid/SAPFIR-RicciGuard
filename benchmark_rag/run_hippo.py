import argparse
from base import data, encoder, save
from hippo_adapter import build, retrieve
import json

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--build",action="store_true")
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--parts",type=int,default=1)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    passages, questions, info = data()
    common=dict(dataset=info["dataset"],index_dir="cache/hippo")
    model=encoder()
    if a.build:
        st=build(passages,model,"upstream",**common)
        print("INDEX",json.dumps(st),flush=True)
    if a.smoke or not a.build:
        from generate import Generator
        reader=Generator(n_threads=4)
        start=len(questions)*a.shard//a.parts
        end=len(questions)*(a.shard+1)//a.parts
        if a.smoke: end=start+3
        stats={}
        rows=retrieve(passages,[q["question"] for q in questions[start:end]],
                      model,5,"upstream",generator=reader,stats=stats,**common)
        assert len(rows)==end-start
        save("hippo",rows,info,stats,start=start)

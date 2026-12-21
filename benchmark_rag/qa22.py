"""Evaluate the frozen QA reader on exactly the two prespecified rankings."""
import argparse
from evaluate import GROUPS,GENERATE,run
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--methods",nargs="+",required=True)
    p.add_argument("--shard",type=int,required=True)
    p.add_argument("--parts",type=int,required=True)
    a=p.parse_args()
    GROUPS["frozen"]=a.methods
    GENERATE.update(a.methods)
    run("frozen",a.shard,a.parts)

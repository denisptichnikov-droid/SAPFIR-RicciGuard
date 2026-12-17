"""Use an independent source JSON or JSONL containing train rows in HotpotQA-style schema.
python data/twowiki/project.py INPUT.json OUTPUT.jsonl
The included row IDs specify the exact accessible subset and ordering.
"""
import json
from pathlib import Path
import sys


def project(records, fixture):
    lookup = {row.get("id",row.get("_id")):row for row in records}
    ids = {}
    def idx(s):
        return ids.setdefault(s,len(ids))
    for pos,qid,_,_ in fixture:
        row=lookup[qid]
        tri=row["evidences"]
        ok=(row["type"]=="compositional" and len(tri)==2 and
            tri[0][2]==tri[1][0] and tri[1][2]==row["answer"])
        yield [pos,qid,int(ok),[[idx(u),p,idx(v)] for u,p,v in tri]]


if __name__=="__main__":
    raw=Path(sys.argv[1]).read_text(encoding="utf-8-sig")
    records=json.loads(raw) if raw.lstrip().startswith("[") else [json.loads(x) for x in raw.splitlines()]
    fixture=[json.loads(line) for line in Path(__file__).with_name("evidence.jsonl").read_text().splitlines()]
    output=list(project(records,fixture))
    Path(sys.argv[2]).write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in output),encoding="utf-8")
    print("Matching projected rows",sum(a==b for a,b in zip(output,fixture)),"of",len(fixture))

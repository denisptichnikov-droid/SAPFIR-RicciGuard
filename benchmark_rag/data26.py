"""New questions after the earlier evaluation pools. No need for the rankings or scores."""
from pathlib import Path
import sys
import json
import hashlib
import fresh22 as f
from load_sets import prior,fetch

def main(tag):
    if tag in ["qasc","news","frames"]:
        from outside26 import prepare
        prepare(tag)
    elif tag=="musique":
        import mu26
        mu26.main()
    elif tag=="hotpotqa":
        import hot22
        hot22.N=1100
        hot22.main(offset=4800)
    else:
        assert tag==f.TW
        args=(tag,f.download(tag),fetch(tag),fetch(tag+"_corpus"))
        banned=set(map(str,prior(tag)))
        old,_=f.prepare(*args,banned)
        ids={str(q["id"]) for q in old["questions"]}
        assert len(ids)==1600
        second,_=f.prepare(*args,banned|ids)
        ids.update(str(q["id"]) for q in second["questions"])
        assert len(ids)==3200
        third,_=f.prepare(*args,banned|ids)
        ids.update(str(q["id"]) for q in third["questions"])
        assert len(ids)==4800
        data,stats=f.prepare(*args,banned|ids)
        assert not ids.intersection(str(q["id"]) for q in data["questions"])
        assert not set(map(f.question_key,old["questions"]+second["questions"]+third["questions"])).intersection(map(f.question_key,data["questions"]))
        p=Path("corpus")
        p.mkdir(exist_ok=True)
        b=json.dumps(data,ensure_ascii=False,separators=(",",":")).encode()
        stats["input_sha256"]=hashlib.sha256(b).hexdigest()
        (p/"input.json").write_bytes(b)
        (p/"data_summary.json").write_text(json.dumps(stats))
    print("META26",Path("corpus/data_summary.json").read_text())

if __name__=="__main__":
    main(sys.argv[1])

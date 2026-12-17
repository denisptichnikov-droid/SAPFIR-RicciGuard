"""Build an anonymised snapshot from ggb/nobel-prize-dataset, 2001-2020."""
import csv
import json
from pathlib import Path
import sys
from collections import Counter


def project(path):
    ids, facts = {},set()
    def node(*a):
        return ids.setdefault(a,len(ids))
    with open(path,encoding="utf-8-sig",newline="") as stream:
        for row in csv.DictReader(stream):
            cat,y = row["category"],row["year"]
            if cat not in {"physics","chemistry","medicine"} or not "2001"<=y<="2020":
                continue
            p = node("laureate",row["id"])
            a = node("award",cat,y)
            facts.update([(p,"award",a),(a,"recipient",p),(a,"year",node("year",y))])
            if row["born"][:4].isdecimal() and row["born"][:4]!="0000":
                facts.add((p,"birth_year",node("year",row["born"][:4])))
            if row["name"] and row["city"] and row["country"]:
                inst = node("institution",row["name"],row["city"],row["country"])
                place = node("city",row["city"],row["country"])
                facts.update([(p,"affiliation",inst),(inst,"city",place)])
    return sorted(facts)


if __name__=="__main__":
    target = Path(__file__).with_name("triples.json")
    rows = json.loads(target.read_text()) if len(sys.argv)==1 else project(sys.argv[1])
    counts = Counter(r for u,r,v in rows)
    assert counts["award"]==155 and counts["year"]==60
    print(counts)
    text = "[\n" + ",\n".join(json.dumps(t,separators=(",",":")) for t in rows)+"\n]\n"
    if "--write" in sys.argv:
        target.write_bytes(text.encode())
    else:
        assert target.read_text()==text

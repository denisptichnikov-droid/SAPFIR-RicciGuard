"""Offline projection of the first Palmer expedition, independent of all outcomes."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
DIGEST = "144f623143c9360fd77322a4f86acb06dc198814dbd2669724c63e6457b907bd"
PROPERTIES = {"species":"Species", "island":"Island", "clutch":"Clutch Completion", "egg_date":"Date Egg"}
INDIVIDUAL = {"sex":"Sex", "mass_g":"Body Mass (g)", "flipper_mm":"Flipper Length (mm)"}
SCHEMAS = [["record_pair", key] for key in PROPERTIES]

def project():
    raw = (HERE / "penguins_raw.csv").read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Source checksum mismatch")
    rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
    assert len(rows) == 344
    groups = defaultdict(list)
    for row in rows:
        if row["studyName"] != "PAL0708":
            continue
        key = re.fullmatch(r"(N[0-9]+)A[12]",row["Individual ID"])
        if not key:
            raise ValueError("Unexpected Individual ID format")
        groups[key.group(1)].append(row)
    assert len(groups) == 55
    triples = set()
    for prefix, pair in groups.items():
        group = "pair:"+prefix
        assert len(pair) == 2 and {r["Individual ID"] for r in pair} == {prefix+"A1",prefix+"A2"}
        for r, field in PROPERTIES.items():
            value = pair[0][field]
            if value in ("NA", "", ".") or value != pair[1][field]:
                raise ValueError("Missing or discordant pair property")
            triples.add((group,r,r+":"+value))
        for row in pair:
            focal = "obs:"+row["Individual ID"]
            triples.add((focal,"record_pair",group))
            for r, field in INDIVIDUAL.items():
                value = row[field]
                if value not in ("NA", "", "."):
                    triples.add((focal,r,r+":"+value))
    return sorted(triples)

def main():
    triples = project()
    nodes = sorted({x for u,_,v in triples for x in (u,v)},key=lambda x:sha256(x.encode()).digest())
    ids = {x:i for i,x in enumerate(nodes)}
    facts = sorted((ids[u],r,ids[v]) for u,r,v in triples)
    print("nodes",len(nodes),"facts",len(facts))
    obj = {"name":"penguins", "schemas":SCHEMAS, "facts":facts}
    raw = (json.dumps(obj,separators=(",",":"))+"\n").encode()
    (HERE/"penguins.json").write_bytes(raw)
    print("SHA256",sha256(raw).hexdigest())

if __name__ == "__main__":
    main()

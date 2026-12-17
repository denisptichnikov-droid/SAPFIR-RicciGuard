"""Rebuild the CC BY-SA 4.0 geography projection from two CSV files, offline."""
import csv
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DIGEST = "dd1356bfd5f70147db1583c1fbff35b11fd92950aa33aa923a43d6a8c8eabd31"


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as src:
        return list(csv.DictReader(src))


def project(iso, borders):
    ids = {x["alpha-2"]: x["alpha-3"] for x in iso if x["region"] and x["sub-region"]}
    codes = {x["alpha-2"] for x in iso}
    adjacent = {code: set() for code in codes}
    for x in borders:
        a, b = x["country_code"], x["country_border_code"]
        if a not in codes or (b and b not in codes):
            raise ValueError(f"Unmatched codes {a} {b}")
        if b:
            adjacent[a].add(b)
    data = []
    for row in iso:
        code = row["alpha-2"]
        if code in ids:
            data.append(dict(country=ids[code], subregion=row["sub-region"], region=row["region"],
                             borders=sorted(ids[b] for b in adjacent[code] if b in ids)))
    return sorted(data, key=lambda x:x["country"])


def verify(rows):
    by_id = {x["country"]: x for x in rows}
    assert len(rows) == len(by_id) == 247
    assert len({x["region"] for x in rows}) == 5
    assert len({x["subregion"] for x in rows}) == len({(x["subregion"],x["region"]) for x in rows}) == 17
    for code, row in by_id.items():
        assert code.isalpha() and code.isupper() and len(code) == 3
        assert row["borders"] == sorted(set(row["borders"]))
        assert all(n != code and code in by_id[n]["borders"] for n in row["borders"])
    assert sum(len(x["borders"]) for x in rows) == 642
    assert sum(not x["borders"] for x in rows) == 84
    raw = "[\n" + ",\n".join("  " + json.dumps(x, separators=(",",":")) for x in rows) + "\n]\n"
    if hashlib.sha256(raw.encode()).hexdigest() != DIGEST:
        raise ValueError("The projection differs from the dated snapshot. Check upstream changes.")
    return raw


if __name__=="__main__":
    path = HERE/"geography.json"
    if len(sys.argv)==3:
        rows = project(read_csv(sys.argv[1]),read_csv(sys.argv[2]))
        path.write_bytes(verify(rows).encode("utf-8"))
    elif len(sys.argv)==1:
        verify(json.loads(path.read_bytes()))
    else:
        raise SystemExit("Use no arguments to verify, or pass all.csv GEODATASOURCE-COUNTRY-BORDERS.CSV")
    print("247 areas, 17 subregions, 5 regions, 321 undirected land borders. Snapshot verified.")

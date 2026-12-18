"""Reproduce the Periodic Table graph, CC BY-SA 3.0. See README.md."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

REV = "a4859536499c2cb7ddf2666d8273e4ec98084d0a"
URL = f"https://raw.githubusercontent.com/Bowserinator/Periodic-Table-JSON/{REV}/PeriodicTableJSON.json"
HASH = "e34d5ea4c20c3fd5c51cef52360d1527e4fbdcaebc141f3b74f4dabd3d910638"
OUT = Path(__file__).resolve().parent
SCHEMAS = [["previous_z", "group"], ["previous_z", "period"]]


def project(raw):
    if sha256(raw).hexdigest() != HASH:
        raise ValueError("PeriodicTableJSON.json checksum mismatch")
    rows = [r for r in json.loads(raw)["elements"] if 1 <= r["number"] <= 118]
    if sorted(r["number"] for r in rows) != list(range(1, 119)):
        raise ValueError("Expected distinct atomic numbers 1 to 118")
    edges = set()
    for r in rows:
        z = r["number"]
        u = f"element:{z}"
        if z > 1:
            edges.add((u, "previous_z", f"element:{z-1}"))
        for field in ("group", "period", "block", "category"):
            edges.add((u, field, f"{field}:{r[field]}"))
    nodes = {x for u, _, v in edges for x in (u, v)}
    ordered = sorted(nodes, key=lambda x: sha256(x.encode("utf-8")).digest())
    ids = {x: i for i, x in enumerate(ordered)}
    facts = sorted((ids[u], r, ids[v]) for u, r, v in edges)
    return {
        "name": "periodic",
        "source": "Adapted from Bowserinator/Periodic-Table-JSON and contributors, " + URL,
        "license": "CC BY-SA 3.0 https://creativecommons.org/licenses/by-sa/3.0/",
        "facts": facts,
        "schemas": SCHEMAS,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local copy of pinned PeriodicTableJSON.json")
    args = parser.parse_args()
    if args.source:
        raw = args.source.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            raw = response.read()
    obj = project(raw)
    tsv = "".join(f"{u}\t{r}\t{v}\n" for u, r, v in obj["facts"])
    for name, data in [("triples.tsv", tsv), ("periodic.json", json.dumps(obj, separators=(",", ":"))+"\n")]:
        data = data.encode("utf-8")
        (OUT / name).write_bytes(data)
        print(name, sha256(data).hexdigest())


if __name__ == "__main__":
    main()

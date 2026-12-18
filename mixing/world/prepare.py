"""Rebuild the ODbL World graph from a pinned, verified countries.csv."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from urllib.request import urlopen


REV = "da0c90f6b93d8f16fc505c4bcec183ccaaef9083"
SOURCE = f"https://raw.githubusercontent.com/mledoze/countries/{REV}/dist/countries.csv"
CHECKSUM = "a88af407ec37fdc7fa7652c08785aefd96f26a944b6653b942410d70ba29db2f"
OUTPUT = Path(__file__).resolve().parents[2] / "build" / "mixing" / "graphs" / "world.json"


def project(data):
    if sha256(data).hexdigest() != CHECKSUM:
        raise ValueError("Unexpected countries.csv checksum")
    rows = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""))
    eligible = [r for r in rows if r["unMember"] == "1"
                and r["capital"] and r["region"] and r["subregion"]]
    chosen = sorted(eligible, key=lambda r: sha256(r["cca3"].encode()).digest())[:96]
    codes = {r["cca3"] for r in chosen}
    if len(codes) != 96:
        raise ValueError("Expected 96 distinct country codes")
    triples = set()
    for row in chosen:
        country = ("country", row["cca3"])
        for capital in row["capital"].split(","):
            triples.add((("capital", capital), "capital_of", country))
        for field in ("region", "subregion"):
            triples.add((country, field, (field, row[field])))
        for language in filter(None, row["languages"].split(",")):
            triples.add((country, "language", ("language", language)))
        for other in codes.intersection(row["borders"].split(",")):
            triples.add((country, "borders", ("country", other)))
    vertices = sorted({x for u, _, v in triples for x in (u, v)})
    ids = {x: i for i, x in enumerate(vertices)}
    facts = sorted((ids[u], r, ids[v]) for u, r, v in triples)
    return {
        "name": "world",
        "source": f"Adapted from mledoze/countries and contributors, {SOURCE}",
        "license": "ODbL 1.0 https://opendatacommons.org/licenses/odbl/1-0/",
        "facts": facts,
        "schemas": [["capital_of", "region"], ["capital_of", "subregion"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local copy of the exact source CSV")
    args = parser.parse_args()
    if args.source:
        data = args.source.read_bytes()
    else:
        with urlopen(SOURCE, timeout=60) as response:
            data = response.read()
    graph = project(data)
    body = (json.dumps(graph, separators=(",", ":")) + "\n").encode()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_bytes(body)
    print(OUTPUT.name, sha256(body).hexdigest())


if __name__ == "__main__":
    main()

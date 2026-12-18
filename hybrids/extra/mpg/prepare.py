"""Reproduce the EPA mpg benchmark from the pinned ggplot2 source."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen
import csv
from io import StringIO

NAME = "mpg"
REV = "58993d85fff07dcd5683647cf1575ab4b0ceb6f4"
URL = f"https://raw.githubusercontent.com/tidyverse/ggplot2/{REV}/data-raw/mpg.csv"
DIGEST = "d3b426489bc03bbb96c9376cb1869a6166963d18b7bb7f6583388aa05b27725e"


def project(data):
    rows = list(csv.DictReader(StringIO(data.decode("utf-8"))))
    assert len(rows) == 234
    # Row index identifies a measurement record, not a unique vehicle.
    records = sorted(enumerate(rows, 1),
                     key=lambda item: sha256(str(item[0]).encode()).digest())[:168]
    models = {r["model"] for _, r in records}
    facts = set()
    for i, r in records:
        root = ("record", str(i))
        facts.add((root, "model", ("model", r["model"])))
        for key in ("cty", "hwy"):
            facts.add((root, key, (key, r[key])))
    # Use the entire source to detect ambiguous classes of a sampled model.
    for r in rows:
        if r["model"] in models:
            for key in ("manufacturer", "class"):
                facts.add((("model", r["model"]), key, (key, r[key])))
    return encode(facts, [["model", "manufacturer"], ["model", "class"]])


def encode(facts, schemas):
    nodes = sorted({v for src, _, dst in facts for v in (src, dst)})
    ids = {v: i for i, v in enumerate(nodes)}
    triples = sorted((ids[u], r, ids[v]) for u, r, v in facts)
    obj = {"name": NAME, "facts": triples, "schemas": schemas}
    return (json.dumps(obj, separators=(",", ":")) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local copy of the exact source file")
    args = parser.parse_args()
    if args.source:
        data = args.source.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            data = response.read()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError(f"Bad source SHA-256 for {NAME}")
    output = project(data)
    path = Path(__file__).with_name(NAME + ".json")
    if path.exists():
        if output != path.read_bytes():
            raise ValueError(f"Projection disagrees with {path}")
    else:
        path.write_bytes(output)
    print(NAME, sha256(output).hexdigest())


if __name__ == "__main__":
    main()

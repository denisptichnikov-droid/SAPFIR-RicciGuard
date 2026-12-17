"""Project the two pinned Microsoft GraphRAG CSVs into numeric records only."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
BLOBS = {"relationships": "ed81af0e8071350627082d05fe4381e6eac427df",
         "entities": "a0bd2e7f8971c6632a1f4f9d62610718792d625b"}
TYPES = {"PERSON": 1, "GEO": 2, "EVENT": 3, "ORGANIZATION": 4}


def read(root, name):
    raw = (root / f"{name}.csv").read_bytes()
    blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if blob != BLOBS[name]:
        raise ValueError(f"{name}: expected Git blob {BLOBS[name]}, got {blob}")
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline="")))


def project(root):
    ent = read(root, "entities")
    rel = read(root, "relationships")
    key = {r["title"]: int(r["human_readable_id"]) for r in ent}
    assert sorted(key.values()) == list(range(len(ent)))
    names = {r[c] for r in rel for c in ("source", "target")}
    for name in sorted(names - key.keys()):
        key[name] = len(key)
    tokens = re.compile(r"[0-9a-f]{128}")
    ids = sorted({t for r in ent+rel for t in tokens.findall(r["text_unit_ids"])})
    unit = {name: i for i, name in enumerate(ids)}

    def units(row):
        text = row["text_unit_ids"]
        assert not re.sub(r"[\[\]'\s]", "", tokens.sub("", text))
        result = sorted({unit[t] for t in tokens.findall(text)})
        assert result
        return result

    entities = sorted([[key[r["title"]], TYPES[r["type"]], units(r)] for r in ent])
    entities += [[key[name], 0, []] for name in sorted(names - {r["title"] for r in ent})]
    rows = [[key[r["source"]], key[r["target"]], float(r["weight"]), units(r)]
            for r in rel]
    assert (len(entities), len(rows), len(unit)) == (561, 978, 42)
    return dict(entities=entities, relationships=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path, help="Local directory with original CSV files")
    cli.add_argument("--check", action="store_true", help="Compare instead of writing")
    args = cli.parse_args()
    for name, rows in project(args.directory).items():
        file = HERE / (name + ".json")
        data = "[\n" + ",\n".join(json.dumps(row, separators=(",", ":")) for row in rows) + "\n]\n"
        if args.check:
            if file.read_text(encoding="utf-8") != data:
                raise ValueError(f"mismatch in {file}")
        else:
            file.write_text(data, encoding="utf-8", newline="\n")
        print(name, len(rows), "OK")

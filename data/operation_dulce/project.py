"""Rebuild numeric GraphRAG records from Microsoft's pinned Operation Dulce tables."""
import argparse
import hashlib
import json
from io import BytesIO
from zipfile import ZipFile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE = "4697bd10bdc2ed2f2176d86b28d7f251888bc0bd"
TYPES = {"": 0, "PERSON": 1, "GEO": 2, "EVENT": 3, "ORGANIZATION": 4}


def read(path):
    import pyarrow.parquet as pq

    raw = path.read_bytes()
    blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if blob != ARCHIVE:
        raise ValueError(f"expected Git blob {ARCHIVE}, got {blob}")
    with ZipFile(BytesIO(raw)) as z:
        def table(name, cols):
            data = z.read(f"create_final_{name}.parquet")
            return pq.read_table(BytesIO(data), columns=cols).to_pylist()

        return (table("entities", ["name", "human_readable_id", "type", "text_unit_ids"]),
                table("relationships", ["source", "target", "weight", "text_unit_ids"]))


def project(ent, rel):
    key = {r["name"]: int(r["human_readable_id"]) for r in ent}
    assert sorted(key.values()) == list(range(len(ent)))
    names = {r[c] for r in rel for c in ("source", "target")}
    assert names <= key.keys()
    ids = sorted({t for r in ent + rel for t in r["text_unit_ids"]})
    unit = {name: i for i, name in enumerate(ids)}

    def units(row):
        return sorted({unit[t] for t in row["text_unit_ids"]})

    entities = sorted([[key[r["name"]], TYPES[r["type"]], units(r)] for r in ent])
    rows = [[key[r["source"]], key[r["target"]], float(r["weight"]), units(r)]
            for r in rel]
    assert (len(entities), len(rows), len(unit)) == (89, 373, 50)
    return dict(entities=entities, relationships=rows)


def save(projected, check=False):
    for name, rows in projected.items():
        file = HERE / (name + ".json")
        data = "[\n" + ",\n".join(json.dumps(row, separators=(",", ":")) for row in rows) + "\n]\n"
        if check:
            if file.read_text(encoding="utf-8") != data:
                raise ValueError(f"mismatch in {file}")
        else:
            file.write_text(data, encoding="utf-8", newline="\n")
        print(name, len(rows), "OK")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path, help="Path to original dataset.zip")
    cli.add_argument("--check", action="store_true", help="Compare instead of writing")
    args = cli.parse_args()
    save(project(*read(args.archive)), args.check)

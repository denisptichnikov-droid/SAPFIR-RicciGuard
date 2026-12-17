"""Convert the pinned MMGraphRAG Dice Loss graph to numeric records."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import networkx as nx

HERE = Path(__file__).resolve().parent
BLOB = "8a42b01d0a7bdf03305029314f7b82b5873ed09f"
TYPES = {"UNKNOWN": 0, "PERSON": 1, "GEO": 2, "EVENT": 3,
         "ORGANIZATION": 4, "CONCEPT": 5, "TABLE": 6}


def project(path):
    raw = path.read_bytes()
    blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if blob != BLOB:
        raise ValueError(f"expected Git blob {BLOB}, got {blob}")
    g = nx.read_graphml(io.BytesIO(raw))
    assert not g.is_directed() and not g.is_multigraph() and not nx.number_of_selfloops(g)
    key = {v: i for i, v in enumerate(sorted(g))}
    attrs = [*g.nodes.values(), *g.edges.values()]
    ids = sorted({t for r in attrs for t in r["source_id"].split("<SEP>")})
    unit = {name: i for i, name in enumerate(ids)}

    def units(row):
        return sorted({unit[t] for t in row["source_id"].split("<SEP>")})

    entities = sorted([[key[v], TYPES[d["entity_type"].strip('"')], units(d)]
                       for v, d in g.nodes(data=True)])
    rows = sorted([[min(key[u], key[v]), max(key[u], key[v]), float(d["weight"]), units(d)]
                   for u, v, d in g.edges(data=True)])
    assert (len(entities), len(rows), len(unit)) == (415, 214, 16)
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
    cli.add_argument("graph", type=Path, help="Original graph_chunk_entity_relation.graphml")
    cli.add_argument("--check", action="store_true", help="Compare instead of writing")
    args = cli.parse_args()
    save(project(args.graph), args.check)

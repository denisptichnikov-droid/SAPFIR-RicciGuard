"""Recreate the five numeric projections from pinned NVIDIA LightRAG GraphMLs."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
from urllib.parse import quote
from urllib.request import urlopen
import xml.etree.ElementTree as ET

BASE = Path(__file__).resolve().parent
REV = "00ada80e061c8dc52bde21f03c19bc48b66acce6"
SUBDIR = "projects/intelliexo-ai-advisor-panel/data"
FILENAME = "graph_chunk_entity_relation.graphml"
BLOBS = {
    "einstein": ("Albert Einstein", "dfd28a952a3c4c21644443f7480a19522fdc8ca1"),
    "confucius": ("Confucius", "651911e61b3d1a2aa88243a48b1aa939cd22b129"),
    "kahneman": ("Daniel Kahneman", "098b1113177ad32f42cc0b57cf7f2718b6e8f1ec"),
    "yang": ("Jimmy O Yang", "526504a1a12b75993495bf55be7c2f0048b4883d"),
    "lee": ("Lee Kuan Yew", "5fb6e9c5d99ac22c45422723c66390b9d9a2322e"),
}
NS = "{http://graphml.graphdrawing.org/xmlns}"


def read_graphml(root, name):
    person, expected = BLOBS[name]
    path = f"{SUBDIR}/{person}/{FILENAME}"
    if root is None:
        url = f"https://raw.githubusercontent.com/NVIDIA/nvaitc-aps-project-demos/{REV}/"
        with urlopen(url + quote(path), timeout=30) as response:
            raw = response.read()
    else:
        raw = (root / path).read_bytes()
    actual = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if actual != expected:
        raise ValueError(f"{name}: expected Git blob {expected}, got {actual}")
    return raw


def project(raw):
    root = ET.fromstring(raw)
    fields = {k.get("id"): k.get("attr.name") for k in root.findall(NS + "key")}
    graph = root.find(NS + "graph")
    if graph.get("edgedefault") != "undirected":
        raise ValueError("unexpected graph type")
    keys, types, units = {}, {}, {}
    nodes, edges, pairs = [], [], set()

    def data(e):
        return {fields[t.get("key")]: t.text for t in e.findall(NS + "data")}

    def sources(d):
        parts = d["source_id"].split("<SEP>")
        if not all(re.fullmatch(r"chunk-[0-9a-f]{32}", s) for s in parts):
            raise ValueError("unexpected source ID")
        return sorted({units.setdefault(s, len(units)) for s in parts})

    for node in graph.findall(NS + "node"):
        d = data(node)
        key = node.attrib["id"]
        if key in keys:
            raise ValueError("duplicate vertex ID")
        keys[key] = len(keys)
        typ = types.setdefault(d["entity_type"], len(types) + 1)
        nodes.append([keys[key], typ, sources(d)])
    for edge in graph.findall(NS + "edge"):
        d = data(edge)
        u, v = edge.attrib["source"], edge.attrib["target"]
        pair = tuple(sorted((u, v)))
        if u == v or pair in pairs:
            raise ValueError("unexpected loop or parallel edge")
        pairs.add(pair)
        weight = float(d["weight"])
        edges.append([keys[u], keys[v], int(weight) if weight.is_integer() else weight, sources(d)])
    return {"entities": nodes, "relationships": edges}, (set(keys), set(units), pairs)


def check_or_write(name, tables, check):
    for stem, rows in tables.items():
        path = BASE / name / (stem + ".json")
        if check:
            if json.loads(path.read_text(encoding="utf-8")) != rows:
                raise ValueError(f"mismatch: {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            data = "[\n" + ",\n".join(json.dumps(x, separators=(",", ":")) for x in rows) + "\n]\n"
            path.write_text(data, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, help="Local checkout of the pinned NVIDIA commit")
    cli.add_argument("--check", action="store_true", help="Compare projection instead of writing")
    args = cli.parse_args()
    identity = {}
    for name in BLOBS:
        tables, identity[name] = project(read_graphml(args.root, name))
        check_or_write(name, tables, args.check)
        print(name, "nodes/chunks/edges", tuple(map(len, identity[name])))
    for a, b in combinations(BLOBS, 2):
        overlap = tuple(len(s & t) for s, t in zip(identity[a], identity[b]))
        print(a, b, "shared IDs (nodes/chunks/edges)", overlap)

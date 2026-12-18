"""Reproduce the three WebKB graph projections from Geom-GCN with stdlib."""

import argparse
from collections import defaultdict
from hashlib import sha1, sha256
import json
from pathlib import Path
from urllib.request import urlopen


OUT = Path(__file__).resolve().parents[2] / "build" / "expansion" / "webkb"
REV = "1124af17444d7fd09686504ec46caa3f39f4f632"
BASE = f"https://raw.githubusercontent.com/bingzhewei/geom-gcn/{REV}/new_data"
FILES = ("out1_graph_edges.txt", "out1_node_feature_label.txt")
BLOBS = {
    "cornell": ("70ea992309dad666b0613f4b5c6ec3cf71bacd2a",
                "8944a0aa155bee13beab80942ed49ccdfb378599"),
    "texas": ("f47b4a0405222a66eaf8876444d1d2c45203fd7a",
              "b24f9e51ebfc1e3a975fd8be5310684af08fea7d"),
    "wisconsin": ("42346ca61adf306e27434ba195219109fb043733",
                  "2026f5b940af57f558680f5c6f126053cb2cbd27"),
}


def read_table(campus, filename, expected, refresh):
    path = OUT / "cache" / campus / filename
    update = refresh or not path.exists()
    if update:
        with urlopen(f"{BASE}/{campus}/{filename}", timeout=60) as response:
            data = response.read()
    else:
        data = path.read_bytes()
    actual = sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: Git blob {actual} != {expected}")
    if update:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    lines = data.decode("utf-8").splitlines()
    return [line.split("\t") for line in lines[1:]]


def project(campus, edge_rows, node_rows):
    labels = {int(v): 10000 + int(label) for v, _, label in node_rows}
    if len(labels) != len(node_rows) or labels.keys() & set(labels.values()):
        raise ValueError("Duplicate page or category/page ID collision")
    links = []
    outgoing = defaultdict(set)
    loops = 0
    for source, target in edge_rows:
        u, v = int(source), int(target)
        if u not in labels or v not in labels:
            raise ValueError("Unknown page ID")
        if u == v:
            loops += 1
            continue
        links.append([u, "link", v])
        outgoing[u].add(v)
    categories = [[v, "category", label] for v, label in sorted(labels.items())]
    graph = {"name": "webkb_" + campus, "facts": links + categories,
             "schemas": [["link", "category"]]}
    counts = {
        "pages": len(labels),
        "categories": len(set(labels.values())),
        "raw_rows": len(edge_rows),
        "loops": loops,
        "link_facts": len(links),
        "directed_links": sum(map(len, outgoing.values())),
        "undirected_links": len({tuple(sorted((u, v))) for u, _, v in links}),
        "roots_with_links": len(outgoing),
        "one_link": sum(len(vs) == 1 for vs in outgoing.values()),
        "one_answer": sum(len({labels[v] for v in vs}) == 1 for vs in outgoing.values()),
    }
    counts["vertices"] = counts["pages"] + counts["categories"]
    counts["edges"] = counts["undirected_links"] + counts["pages"]
    return graph, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Download even if cached")
    args = parser.parse_args()
    for campus, expected in BLOBS.items():
        tables = [read_table(campus, f, h, args.refresh) for f, h in zip(FILES, expected)]
        graph, counts = project(campus, *tables)
        data = (json.dumps(graph, separators=(",", ":")) + "\n").encode()
        (OUT / (graph["name"] + ".json")).write_bytes(data)
        print(campus, counts, sha256(data).hexdigest())


if __name__ == "__main__":
    main()

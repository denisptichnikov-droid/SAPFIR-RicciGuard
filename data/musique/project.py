"""Recreate anonymized, unit-weight MuSiQue topologies from pinned GraphRAG files."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
import time
from urllib.error import URLError
from urllib.request import urlopen
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent
REPO = "Baltsat/GraphRAG_benchmarking"
REV = "a78c1149e0ebbb35ac8307a588040527552bd0c1"
BASE = "GraphRag_musique_and_hotspot/ragtest_musique/output"
PROJECTION = "37d6036fe55242f66a7676a24cf2ac32506c99df4ef6a2ceffc1e1bd07d7b597"
NS = "{http://graphml.graphdrawing.org/xmlns}"


def download(path):
    url = f"https://raw.githubusercontent.com/{REPO}/{REV}/{path}"
    for attempt in range(3):
        try:
            with urlopen(url, timeout=45) as stream:
                return stream.read()
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def project(raw, *, return_sources=False):
    root = ET.fromstring(raw)
    # Seven records use d6 for the edge source IDs, not d5.
    source, = [k.attrib["id"] for k in root.findall(NS + "key")
               if k.get("for") == "edge" and k.get("attr.name") == "source_id"]
    graph, = root.findall(NS + "graph")
    if graph.get("edgedefault") != "undirected":
        raise ValueError("unexpected orientation")
    nodes = [v.attrib["id"] for v in graph.findall(NS + "node")]
    ids = {v: i for i, v in enumerate(nodes)}
    if len(ids) != len(nodes):
        raise ValueError("duplicate vertex identifier")
    support = defaultdict(set)
    for edge in graph.findall(NS + "edge"):
        u, v = sorted((ids[edge.attrib["source"]], ids[edge.attrib["target"]]))
        if u == v:
            continue
        chunks, = [d.text for d in edge.findall(NS + "data") if d.get("key") == source]
        for chunk in chunks.split(","):
            if not re.fullmatch("[0-9a-f]{32}", chunk):
                raise ValueError("unexpected source ID")
            support[u, v].add(chunk)
    chunks = sorted(set().union(*support.values()))
    units = {chunk: i for i, chunk in enumerate(chunks)}
    rows = [[u, v, 1, sorted(units[s] for s in attached)]
            for (u, v), attached in sorted(support.items())]
    incident = defaultdict(list)
    for (u, v), shared in support.items():
        incident[u].append(shared)
        incident[v].append(shared)
    paths = sum(2 for adj in incident.values() for a, b in combinations(adj, 2) if a & b)
    stats = dict(nodes=len(nodes), edges=len(rows), units=len(chunks), ordered_paths=paths)
    return (rows, stats, chunks) if return_sources else (rows, stats)


def source_components(chunks):
    """Transitive groups of graphs linked by at least one original edge source."""
    groups = {graph_id: {graph_id} for graph_id in chunks}
    owner = {}
    for graph_id, sources in chunks.items():
        for source in sources:
            peer = owner.setdefault(source, graph_id)
            if groups[graph_id] is not groups[peer]:
                merged = groups[graph_id] | groups[peer]
                for other in merged:
                    groups[other] = merged
    labels = sorted({min(group) for group in groups.values()})
    return {key: labels.index(min(group)) for key, group in groups.items()}


def rebuild(row, source):
    graph_id = row["id"]
    path = f"{BASE}/{graph_id}/artifacts/summarized_graph.graphml"
    if not re.fullmatch(r"[234]hop[0-3]?__\d+(?:_\d+)+", graph_id) or row["path"] != path:
        raise ValueError(f"unexpected path for {graph_id}")
    raw = (source / path).read_bytes() if source else download(path)
    blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if blob != row["blob_sha1"]:
        raise ValueError(f"Git blob mismatch for {graph_id}")
    rows, counts, chunks = project(raw, return_sources=True)
    if any(row[key] != count for key, count in counts.items()):
        raise ValueError(f"projection mismatch for {graph_id}")
    return graph_id, rows, chunks


def encode(data):
    lines = [json.dumps(key) + ":" + json.dumps(data[key], separators=(",", ":"))
             for key in sorted(data)]
    return ("{\n" + ",\n".join(lines) + "\n}\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="local upstream checkout, instead of HTTPS")
    parser.add_argument("--output", type=Path, default=ROOT / "relationships.json")
    parser.add_argument("--check", action="store_true", help="verify local projection offline")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    rows = manifest["graphs"]
    if (manifest["repository"], manifest["revision"]) != (REPO, REV):
        raise ValueError("unexpected repository or revision")
    if len(rows) != 92 or len({r["id"] for r in rows}) != 92:
        raise ValueError("need exactly 92 unique graphs")
    if args.check:
        data = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            artifacts = list(pool.map(lambda row: rebuild(row, args.source), rows))
        data = {key: edges for key, edges, _ in artifacts}
        components = source_components({key: chunks for key, _, chunks in artifacts})
        if components != {r["id"]: r["source_component"] for r in rows}:
            raise ValueError("source overlap groups differ from the manifest")
    encoded = encode(data)
    if hashlib.sha256(encoded).hexdigest() != PROJECTION:
        raise ValueError("aggregate projection SHA-256 mismatch")
    if not args.check:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_bytes(encoded)
    print(f"Verified {len(data)} graphs, {sum(map(len, data.values()))} edges, SHA-256 {PROJECTION}")


if __name__ == "__main__":
    main()

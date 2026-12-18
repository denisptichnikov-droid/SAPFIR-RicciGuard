"""Reproduce the two RicciGuard KG slices with the Python standard library."""

import argparse
from collections import defaultdict
from hashlib import sha1, sha256
import json
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build" / "expansion" / "kg"
SOURCES = {
    "codex_music": {
        "path": "tsafavi/codex/3132e426c2a6b643b70bad679905a3a6270be440/data/triples/codex-s",
        "blobs": {
            "train": "56aa40d8fb0229a150372cb40096e2f1b5601cef",
            "valid": "d5acbd01f35758bda56d1713cc6ed18c358ce746",
            "test": "e3ac6c3c5e56010b1d6d1bc8c3aad742ac453639",
        },
        "relations": {r: r for r in ("P264", "P17", "P749", "P159", "P136")},
        "first": "P264",
        "second": ("P17", "P749", "P159"),
        "context": ("P136",),
        "digest": "3cff846f9952eeea94df87302d84775dfc8ea78301702c552b72508442e42b0e",
    },
    "fb237_film": {
        "path": "DeepGraphLearning/KnowledgeGraphEmbedding/2e440e0f9c687314d5ff67ead68ce985dc446e3a/data/FB15k-237",
        "blobs": {
            "valid": "1eb92bf5af311b25748db1b5d85db39cb34ba2e8",
            "test": "01f6b3bf2fdc68b4913e816ac859921b740d09ee",
        },
        "relations": {
            "/film/actor/film./film/performance/film": "acted_in",
            "/film/film/language": "language",
            "/film/film/country": "country",
            "/film/film/genre": "genre",
        },
        "first": "acted_in",
        "second": ("language", "country", "genre"),
        "context": (),
        "digest": "45923b22f0066b59a815fb2b72405333b83d02e6ae6b0c3f9928715013391a6d",
    },
}


def fetch_projection(spec):
    rows = []
    for split, expected in spec["blobs"].items():
        url = f"https://raw.githubusercontent.com/{spec['path']}/{split}.txt"
        with urlopen(url, timeout=60) as response:
            data = response.read()
        git_id = sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if git_id != expected:
            raise ValueError(f"{url} Git blob {git_id} != {expected}")
        for line in data.decode("utf-8").splitlines():
            s, p, o = line.split("\t")
            if p in spec["relations"]:
                rows.append(f"{s}\t{spec['relations'][p]}\t{o}\n")
    return "".join(rows).encode("utf-8")


def load_rows(name, spec, refresh=False):
    path = OUT / "raw" / (name + ".tsv")
    update = refresh or not path.exists()
    data = fetch_projection(spec) if update else path.read_bytes()
    if sha256(data).hexdigest() != spec["digest"]:
        raise ValueError(f"{path}: unexpected SHA-256, check inputs or retry --refresh")
    if update:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return [line.split("\t") for line in data.decode("utf-8").splitlines()]


def extract(name, spec, rows):
    first, second = spec["first"], spec["second"]
    # Sample roots before examining paths, target answers or interventions.
    pool = {s for s, p, _ in rows if p == first}
    roots = set(sorted(pool, key=lambda x: (sha256(x.encode()).digest(), x))[:100])
    middle = {o for s, p, o in rows if s in roots and p == first}
    include = (first,) + spec["context"]
    facts = {(s, p, o) for s, p, o in rows if
             (s in roots and p in include) or (s in middle and p in second)}
    nodes = sorted({v for s, _, o in facts for v in (s, o)})
    ids = {v: i for i, v in enumerate(nodes)}
    return {
        "name": name,
        "facts": [[ids[s], p, ids[o]] for s, p, o in sorted(facts)],
        "schemas": [[first, p] for p in second],
    }


def inventory(graph):
    adjacency = defaultdict(set)
    edges = set()
    nodes = set()
    for s, p, o in graph["facts"]:
        adjacency[s, p].add(o)
        edges.add((min(s, o), max(s, o)))
        nodes.update([s, o])
    counts = {}
    for first, second in graph["schemas"]:
        paths = [[o for m in adjacency[s, first] for o in adjacency[m, second]]
                 for s in nodes]
        counts[second] = (sum(len(set(a)) == 1 for a in paths),
                          sum(len(a) == 1 for a in paths))
    return len(nodes), len(edges), len(graph["facts"]), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Download even if cached")
    args = parser.parse_args()
    print("graph | vertices | edges | facts | second hop: (one answer, one path)")
    for name, spec in SOURCES.items():
        graph = extract(name, spec, load_rows(name, spec, args.refresh))
        data = (json.dumps(graph, separators=(",", ":")) + "\n").encode()
        (OUT / (name + ".json")).write_bytes(data)
        print(name, *inventory(graph), sha256(data).hexdigest())


if __name__ == "__main__":
    main()

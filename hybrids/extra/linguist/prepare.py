"""Reproduce the Linguist benchmark. Rebuilding the source requires PyYAML."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen
from collections import Counter

NAME = "linguist"
REV = "ebda35ed17a8c60935e25f0a9845507b1417e479"
URL = f"https://raw.githubusercontent.com/github-linguist/linguist/{REV}/lib/linguist/languages.yml"
DIGEST = "bd94f41e98cbba24ccd0aa4349fa785a908e0a00dafdca878b14ba3d14f2b0ef"
N = {"programming": 32, "data": 24, "markup": 24, "prose": 10}


def project(data):
    import yaml

    languages = yaml.safe_load(data)
    assert len(languages) == 869
    # Suffix uniqueness is determined before sampling languages.
    counts = Counter(ext for d in languages.values() for ext in d.get("extensions", []))
    suffixes = {k: [e for e in d.get("extensions", []) if counts[e] == 1][:2]
                for k, d in languages.items()}
    facts = set()
    for category, size in N.items():
        eligible = [k for k, d in languages.items() if d["type"] == category and suffixes[k]]
        assert len(eligible) >= size
        for k in sorted(eligible, key=lambda x: sha256(x.encode("utf-8")).digest())[:size]:
            d = languages[k]
            node = ("language", k)
            for ext in suffixes[k]:
                facts.add((("extension", ext), "language", node))
            facts.add((node, "type", ("type", category)))
            facts.add((node, "ace_mode", ("ace_mode", d["ace_mode"])))
            if "group" in d:
                facts.add((node, "parent_language", ("language", d["group"])))
    return encode(facts, [["language", "type"], ["language", "ace_mode"]])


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

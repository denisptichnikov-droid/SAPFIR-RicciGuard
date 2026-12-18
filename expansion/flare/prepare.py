"""Inventory only. Do not select RicciGuard settings on the reserve."""
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

REV = "360675726da45d8f416ba57ffff2c0cec05c5e4b"
CACHE = Path(__file__).resolve().parents[2] / "build" / "expansion" / "flare"
SHA = {"flare.json": "fa08f99648d443e576c407701943b3f1c6e0c15d3891754005b98eff136b5c99",
       "flare-dependencies.json": "09103d09895deb8e857fb4bcf4de4729c6917a08fb84cf8e6608f42da569168a"}


def fetch(name):
    path = CACHE / name
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(f"https://raw.githubusercontent.com/vega/vega-datasets/{REV}/data/{name}",
                     timeout=60) as response:
            data = response.read()
    if sha256(data).hexdigest() != SHA[name]:
        raise ValueError(f"{name} checksum mismatch")
    if not path.exists():
        path.write_bytes(data)
    return json.loads(data)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    hierarchy, imports = map(fetch, SHA)
    nodes = {a["id"]: a for a in hierarchy}
    leaves = {i for i in nodes if "size" in nodes[i]}
    facts = {(i, "defined_in" if i in leaves else "parent", a["parent"])
             for i, a in nodes.items() if "parent" in a}
    facts.update((row["source"], "imports", row["target"]) for row in imports)
    assert all(u != v and u in nodes and v in nodes for u, _, v in facts)
    assert len(nodes) == len(hierarchy) == 252
    schemas = [["defined_in", "parent"], ["imports", "defined_in"]]
    payload = dict(name="flare", facts=sorted(facts), schemas=schemas)
    data = (json.dumps(payload, separators=(",", ":")) + "\n").encode()
    (CACHE / "reserve.json").write_bytes(data)
    print("nodes, classes, facts, undirected edges, SHA-256")
    print(len(nodes), len(leaves), len(facts), len({tuple(sorted((u,v))) for u,_,v in facts}),
          sha256(data).hexdigest())


if __name__ == "__main__":
    main()

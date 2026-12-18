"""Rebuild congress.json from a pinned, CC0 Congress Legislators snapshot."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

import yaml

REV = "869220c8d07fd1edbe61c100219e636d08aa97a8"
BASE = "https://raw.githubusercontent.com/unitedstates/congress-legislators/" + REV
HASHES = {
    "legislators-current.yaml": "8663fa3c8d80e72ea75ab9d1deb281c0cbdacb2e1ed97586bd6bf45daf5a7aee",
    "committee-membership-current.yaml": "c5528fcebfa0bbfa9f4d146083d9f9ffaa3483899e60e0562473558574701c18",
}
OUT = Path(__file__).resolve().parent


def by_digest(x):
    return sha256(x.encode("utf-8")).digest()


def read(name, folder):
    if folder is not None:
        raw = (folder / name).read_bytes()
    else:
        with urlopen(f"{BASE}/{name}", timeout=60) as response:
            raw = response.read()
    if sha256(raw).hexdigest() != HASHES[name]:
        raise ValueError(f"{name} checksum mismatch")
    return yaml.load(raw, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def project(legislators, memberships):
    terms = {p["id"]["bioguide"]: p["terms"][-1] for p in legislators}
    senators = {i for i, t in terms.items() if t["type"] == "sen"}
    states = {terms[i]["state"] for i in senators}
    if len(states) != 50 or len(senators) != 100:
        raise ValueError("Unexpected Senate composition")
    edges = set()
    chosen = set(senators)
    for i in senators:
        t = terms[i]
        edges.add(("state:" + t["state"], "senator_" + str(t["class"]), "member:" + i))
    for state in sorted(states):
        reps = [i for i, t in terms.items() if t["type"] == "rep" and t["state"] == state]
        if not reps:
            raise ValueError("No House representative in " + state)
        for i in sorted(reps, key=by_digest)[:3]:
            edges.add(("member:" + i, "represents", "state:" + state))
            chosen.add(i)
    for code, members in memberships.items():
        if len(code) == 4:
            for record in members:
                i = record.get("bioguide")
                if i in chosen:
                    edges.add(("member:" + i, "sits_on", "committee:" + code))
    nodes = {x for u, _, v in edges for x in (u, v)}
    ids = {x: j for j, x in enumerate(sorted(nodes, key=by_digest))}
    return {
        "name": "congress",
        "source": "Adapted from unitedstates/congress-legislators at https://github.com/unitedstates/congress-legislators/tree/" + REV,
        "license": "CC0 1.0 https://creativecommons.org/publicdomain/zero/1.0/",
        "facts": sorted((ids[u], r, ids[v]) for u, r, v in edges),
        "schemas": [["represents", "senator_" + str(k)] for k in (1, 2, 3)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local directory with both pinned YAML files")
    args = parser.parse_args()
    obj = project(read("legislators-current.yaml", args.source),
                  read("committee-membership-current.yaml", args.source))
    data = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
    (OUT / "congress.json").write_bytes(data)
    print("congress.json", sha256(data).hexdigest())


if __name__ == "__main__":
    main()

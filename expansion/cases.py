"""Matched two-hop corruptions and a symmetric negative control."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "build" / "expansion"
PANELS = ("codex_music", "fb237_film", "f1db", "openflights")
WEBKB = ("webkb_cornell", "webkb_texas", "webkb_wisconsin")
SOURCE_SHA256 = {
    "webkb_cornell": "6540125d3aa3051b1cfef32dfadacfdab720768c658c4b5b284f6f94363056b6",
    "webkb_texas": "2c7f38c34018687cefb5c90ddfe19033b17241774b4985a64abaed81544c92d4",
    "webkb_wisconsin": "2567d7cec807ba4d84429c85e1830a87dffffdaccfb21bef617b750f8d216fb5",
    "f1db": "dae99a424d312559470faac3c9086cd1142a57af3423f2ea02b4901c63d09322",
    "openflights": "525b64c3676c11482f1f2cb16a34a44beaa259601dcd2193c33c3f2355cdd48f",
    "codex_music": "01df17dd3e84948f42f11bc2d981daf445c5a4843ee59ade83a1c650d3dc2ce9",
    "fb237_film": "8da45ac5a0d54b7ac58bf62042f653f1bfe6bef5766648d535b27da22e87aa8d",
}
SEEDS = range(38101, 38109)
MODES = ("first", "second", "swap")


def pair(u, v):
    return min(u, v), max(u, v)


def graph(facts):
    g = nx.Graph()
    g.add_edges_from(sorted({pair(u, v) for u, _, v in facts}))
    return g


def index(facts):
    out = defaultdict(set)
    for u, r, v in facts:
        out[u, r].add(v)
    return out


def paths(ix, key):
    u, r, s = key
    return sorted((v, z) for v in ix.get((u, r), ()) for z in ix.get((v, s), ()))


def questions(facts, schemas):
    ix = index(facts)
    cases = {}
    for u in sorted({u for u, _, _ in facts}):
        for r, s in sorted(schemas):
            key = u, r, s
            ps = paths(ix, key)
            if len(ps) == 1 and len({u, *ps[0]}) == 3:
                cases[key] = ps[0]
    return cases


def load(panel):
    if panel not in PANELS + WEBKB:
        raise ValueError("unscored source")
    group = "kg" if panel in PANELS[:2] else "relations"
    if panel in WEBKB:
        group = "webkb"
    path = CACHE / group / (panel + ".json")
    if not path.exists():
        path = ROOT / "expansion" / "frozen" / path.name
    data = path.read_bytes()
    if sha256(data).hexdigest() != SOURCE_SHA256[panel]:
        raise ValueError(f"{path}: wrong projected dataset")
    d = json.loads(data)
    facts = sorted(map(tuple, d["facts"]))
    assert all(u != v for u, _, v in facts) and len(facts) == len(set(facts))
    assert d["name"] == panel
    return facts, questions(facts, d["schemas"])


def batches(facts, qs, seed, swap=False, limit=12):
    """Offer the same donor to each target in first and second scenarios."""
    rng = random.Random(seed)
    subjects = set()
    edges = {pair(u, v) for u, _, v in facts}
    modes = ["swap"] if swap else ["first", "second"]
    edits = {m: {} for m in modes}
    keys = list(qs)
    rng.shuffle(keys)

    def valid(batch):
        added = {pair(u, v) for u, _, v in batch.values()}
        if len(added) != len(batch) or edges & added or any(u == v for u, v in added):
            return False
        ix = index(facts + list(batch.values()))
        for key in batch:
            ps = paths(ix, key)
            if len(ps) != 2 or len({z for _, z in ps}) != 2:
                return False
            if qs[key] not in ps or any(len({key[0], v, z}) < 3 for v, z in ps):
                return False
        return True

    for key in keys:
        u, r, s = key
        v, z = qs[key]
        if u in subjects:
            continue
        donors = [k for k in qs if k[1:] == (r, s) and k[0] != u and qs[k][1] != z
                  and (not swap or k[0] not in subjects)]
        rng.shuffle(donors)
        # Each distinct donor question has the same chance to be tried first.
        for other in donors:
            w, y = qs[other]
            if swap:
                step = {"swap": {key: (u, r, w), other: (other[0], r, v)}}
            else:
                step = {"first": {key: (u, r, w)}, "second": {key: (v, s, y)}}
            trial = {m: edits[m] | step[m] for m in modes}
            if all(valid(batch) for batch in trial.values()):
                edits = trial
                subjects.update(k[0] for k in step[modes[0]])
                break
        if len(subjects) >= limit:
            break
    if not subjects:
        raise ValueError("no injectible pair")
    return edits


def case(panel, seed, mode):
    facts, qs = load(panel)
    edits = batches(facts, qs, seed, mode == "swap")[mode]
    return facts, qs, edits

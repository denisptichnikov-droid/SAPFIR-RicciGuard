"""Rebuild or verify the anonymised OpenFootball 2018 projection (CC0)."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import json

HERE = Path(__file__).resolve().parent
DIGEST = "53c99e2d61f9dcb77448bbf41b50ac33444e0ef8e1ce80afd120e73904e15227"


def project(source):
    games = source["matches"]
    if len(games) != 64:
        raise ValueError("Expected the 64 match records from 2018")
    ids = {}
    edges = set()

    def node(kind, key):
        return ids.setdefault((kind, key), len(ids))

    for n, game in enumerate(games):
        match = node("match", n)
        stadium, city = game["ground"].split(", ")
        ground = node("stadium", stadium)
        if city == "St. Petersburg":
            city = "Saint Petersburg"
        edges.add((match, "played_at", ground))
        edges.add((ground, "in_city", node("city", city)))
        edges.add((match, "on_day", node("date", game["date"])))
        score = game["score"].get("et", game["score"]["ft"])
        for side in (1, 2):
            team = node("team", game[f"team{side}"])
            edges.add((match, "participant", team))
            if "group" in game:
                edges.add((team, "drawn_into", node("group", game["group"])))
            entries = game.get(f"goals{side}", [])
            if len(entries) != score[side-1]:
                raise ValueError(f"Goal count mismatch in record {n}, side {side}")
            for i in range(len(entries)):
                goal = node("goal", (n, side, i))
                edges.add((goal, "scored_in", match))
                edges.add((goal, "credited_to", team))
    return sorted(edges)


def verify(rows):
    expected = dict(on_day=64, participant=128, played_at=64, in_city=12,
                    drawn_into=32, credited_to=169, scored_in=169)
    assert Counter(p for u,p,v in rows) == expected
    assert len({tuple(sorted((u,v))) for u,p,v in rows}) == len(rows) == 638
    adj = defaultdict(set)
    rel = defaultdict(lambda: defaultdict(set))
    for u,p,v in rows:
        assert u != v
        adj[u].add(v)
        adj[v].add(u)
        rel[p][u].add(v)
    assert set(adj) == set(range(321)) and max(map(len, adj.values())) == 24
    seen, todo = set(), [0]
    while todo:
        u = todo.pop()
        if u not in seen:
            seen.add(u)
            todo.extend(adj[u] - seen)
    assert len(seen) == len(adj)
    for p in expected:
        assert all(len(vals) == (2 if p == "participant" else 1) for vals in rel[p].values())
    for goal, games in rel["scored_in"].items():
        game, = games
        assert rel["credited_to"][goal] <= rel["participant"][game]
    body = "[\n" + ",\n".join("  " + json.dumps(row, separators=(",",":")) for row in rows) + "\n]\n"
    if sha256(body.encode()).hexdigest() != DIGEST:
        raise ValueError("Snapshot changed. Check the upstream version and order of the records.")
    return body


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, help="Local 2018/worldcup.json file")
    parser.add_argument("--write", action="store_true", help="Write verified projection")
    args = parser.parse_args()
    saved = HERE / "triples.json"
    if args.write and args.source is None:
        parser.error("--write requires the source file")
    rows = (project(json.loads(args.source.read_bytes())) if args.source is not None
            else json.loads(saved.read_bytes()))
    serialized = verify(rows)
    if args.write:
        saved.write_bytes(serialized.encode())
    elif serialized != saved.read_text(encoding="utf-8"):
        raise ValueError("Projection differs from the checked-in file")
    print("2018 World Cup projection verified, 321 vertices and 638 facts.")

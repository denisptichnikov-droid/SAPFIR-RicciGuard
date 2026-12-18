"""Factual two-hop panel from OpenFootball. Preparation never scores a method."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

from expansion import cases

REV = "254520874b77d916d77ce64888e7889963b4efc6"
CACHE = cases.ROOT / "build" / "mixing"
TARGET = CACHE / "graphs" / "sport.json"
DIGESTS = {
    "2022-23/de.1.json": "b0c052dc75836dfc6b0d3781d35b828851db7377c9f6ccb39643dbbe1964f3bd",
    "2022-23/en.1.json": "8d09f0f9846981626cdfec48903e1f21e7c79aabe6f92535c9e092e8e79b808b",
    "2022-23/es.1.json": "0204c66c919c2cd5cc3d1ba26be4f68592e4e173843162a9e6755182ccf83778",
    "2022-23/fr.1.json": "6301ac1ba1fa0f5b72345759711beac3b3be3c989725cc1c6ef9307ffef692c7",
    "2022-23/it.1.json": "d775fdd375af6998233fbfcd5b33d176cb9d016a981682626c5ce2f95b0c2f88",
    "2023-24/de.1.json": "d104edde48a5e254545eac3d3ed379a09801e1ebcef5c6480e28bc36fcfa202d",
    "2023-24/en.1.json": "03e13eafbf78dfe00d7e89dd3bf6643986eb6e8fd86c7664aeb8c5bc0bed88d0",
    "2023-24/es.1.json": "e4c1e1a958f224ba3c815c898982ab495b9577315cc58ee7a5e7b532960f738b",
    "2023-24/fr.1.json": "fa328cecf4c12232ac77a5d477059eebe16b68b3712ec87800b89efda8ddfb70",
    "2023-24/it.1.json": "47734fc8d2ec34c5529ca814c97d1c86ecddc4a2c8095506d9b12f29cb283308",
}
FR_ALIASES = {
    "Olympique Marseille": "Olympique de Marseille",
    "RC Strasbourg": "RC Strasbourg Alsace",
    "AS Monaco": "AS Monaco FC",
    "Paris Saint-Germain": "Paris Saint-Germain FC",
    "RC Lens": "Racing Club de Lens",
    "Stade Rennais": "Stade Rennais FC 1901",
}
SCHEMAS = [[r, s] for r in ("home", "away") for s in ("league", "prior_wins")]


def read_matches(key):
    path = CACHE / "sport" / key
    if path.exists():
        data = path.read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/openfootball/football.json/{REV}/{key}"
        with urlopen(url, timeout=60) as response:
            data = response.read()
    if sha256(data).hexdigest() != DIGESTS[key]:
        raise ValueError(f"{key} checksum mismatch")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return json.loads(data)["matches"]


def prior_wins(league):
    aliases = FR_ALIASES if league == "fr" else {}
    wins = Counter()
    pairs = set()
    for row in read_matches(f"2022-23/{league}.1.json"):
        a, b = [aliases.get(row[k], row[k]) for k in ("team1", "team2")]
        assert a != b and (a, b) not in pairs
        pairs.add((a, b))
        x, y = row["score"]["ft"]
        wins[a] += int(x > y)
        wins[b] += int(y > x)
    assert len(pairs) == len(wins) * (len(wins) - 1)
    return wins


def project():
    triples = set()
    for league in ("de", "en", "es", "fr", "it"):
        wins = prior_wins(league)
        played = Counter()
        for row in read_matches(f"2023-24/{league}.1.json"):
            if row["round"] not in {"Matchday 1", "Matchday 2", "Matchday 3"}:
                continue
            match = ("match", league, row["date"], row["team1"], row["team2"])
            triples.add((match, "date", ("date", row["date"])))
            for r, k in [("home", "team1"), ("away", "team2")]:
                team = row[k]
                club = ("club", league, team)
                played[team] += 1
                triples.add((match, r, club))
                triples.add((club, "league", ("league", league)))
                if team in wins:
                    triples.add((club, "prior_wins", ("wins", wins[team])))
        assert len(played) == (18 if league in {"fr", "de"} else 20)
        assert set(played.values()) == {3}
    nodes = sorted({n for u, _, v in triples for n in (u, v)})
    ids = {n: i for i, n in enumerate(nodes)}
    print("node types", Counter(n[0] for n in nodes))
    return sorted((ids[u], r, ids[v]) for u, r, v in triples)


def validate(facts):
    qs = cases.questions(facts, SCHEMAS)
    g = cases.graph(facts)
    assert len(qs) == 537 and len(facts) == g.number_of_edges() == 611
    print("nodes, edges, questions", len(g), len(facts), len(qs))
    print("answers by relation", {s: len({z for (_, _, k), (_, z) in qs.items() if k == s})
                                  for s in ("league", "prior_wins")})
    for seed in cases.SEEDS:
        edits = cases.batches(facts, qs, seed, limit=12)
        assert edits["first"].keys() == edits["second"].keys()
        assert len(edits["second"]) == 12
        print(seed, "distinct second-step donor values", len({z for _, _, z in edits["second"].values()}))


def main():
    facts = project()
    validate(facts)
    obj = dict(name="sport", facts=facts, schemas=SCHEMAS)
    data = (json.dumps(obj, separators=(",", ":")) + "\n").encode()
    frozen = Path(__file__).with_name("sport.json")
    if frozen.exists() and frozen.read_bytes().replace(b"\r\n", b"\n") != data:
        raise ValueError("projection disagrees with published sport.json")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_bytes(data)
    print("SHA-256", sha256(data).hexdigest())


if __name__ == "__main__":
    main()

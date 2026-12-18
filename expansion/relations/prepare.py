"""Build the two real-world relational panels using only the Python standard library."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen


OUT = Path(__file__).resolve().parents[2] / "build" / "expansion" / "relations"
CACHE = OUT / "cache"
FLIGHTS = "jpatokal/openflights/2e38b7b630b1ad1341e36357ede6eb8b8247d544"
F1 = "f1db/f1db/93ccdefe40fa5e77d3579d5a1f5535a5dbf080e2"
F1_PATHS = {
    "src/data/seasons/2023/races/01-bahrain/race-results.yml": "9fe9a429fa4278f0c82bd79f5e90520ca0b8ce02",
    "src/data/seasons/2023/races/01-bahrain/race.yml": "f0b5233f844f983d8a60875f7b8cef95d228eade",
    "src/data/seasons/2023/races/02-saudi-arabia/race-results.yml": "1c898051768f87eec1e87f72911604c424d4b5d2",
    "src/data/seasons/2023/races/02-saudi-arabia/race.yml": "faf2321d0805f6bae5f8e30a039d77e6e4413333",
    "src/data/seasons/2023/races/03-australia/race-results.yml": "e0ecce3e33ad8bef3f9c9984a6fdaf70a9926c29",
    "src/data/seasons/2023/races/03-australia/race.yml": "f646f15615c3569619a9a7f71ce7e869c89da5ad",
    "src/data/seasons/2023/races/04-azerbaijan/race-results.yml": "602333d695a6303f57201348c11c4b247dacea22",
    "src/data/seasons/2023/races/04-azerbaijan/race.yml": "3f109a085f284bef0615527f3dd95420dccbd258",
    "src/data/seasons/2023/races/05-miami/race-results.yml": "caf0a04835ca6c0a7fe943b6746cd9ff6751997f",
    "src/data/seasons/2023/races/05-miami/race.yml": "32b25cbbc68df12c0607923187cda439d8d07e9c",
    "src/data/seasons/2023/races/06-monaco/race-results.yml": "48b8e1e4c370dea09308bae386231bfff9435a00",
    "src/data/seasons/2023/races/06-monaco/race.yml": "ae92b53d60e62f61e567520fe4c41b162ad8bec2"
}
HUBS = set("LHR LGW JFK ATL HND NRT FRA MUC AMS SIN PEK PVG SYD MEL DEL BOM CDG ORY MAD BCN".split())
CACHE_SHA256 = {
    "openflights": "dfc79d46c37451fa7f2d0ced049ec00d6d4bdc264f24f6e22f201e590cdc4ea9",
    "f1db": "b00afe0e036e6326f3cc0e2154273b051cb945b0f047d19067810c31d344abd8",
}


def fetch(snapshot, path, blob):
    url = f"https://raw.githubusercontent.com/{snapshot}/{path}"
    with urlopen(url, timeout=60) as response:
        body = response.read()
    if hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest() != blob:
        raise ValueError(f"Git blob mismatch: {path}")
    return body.decode("utf-8")


def extract_openflights():
    airports = fetch(FLIGHTS, "data/airports.dat", "02f6fa493aa6f036b4078db77cb12d5d9b116396")
    routes = fetch(FLIGHTS, "data/routes.dat", "26032bb63c61252961c31bcbd9dd64578f131d2f")
    selected, ids = [], set()
    for line in routes.splitlines():
        _, airline, src, u, dst, v, code, stops, _ = next(csv.reader([line]))
        if src in HUBS and dst in HUBS and not code and stops == "0" and airline != r"\N":
            selected.append(line)
            ids.update([u, v])
    rows = [line for line in airports.splitlines() if line.partition(",")[0] in ids]
    return {"airports": rows, "routes": selected}


def extract_f1db():
    return {path: fetch(F1, path, blob) for path, blob in F1_PATHS.items()}


def load(name, extractor, offline):
    path = CACHE / (name + ".raw")
    if path.exists() or offline:
        raw = path.read_bytes()
    else:
        raw = json.dumps(extractor(), ensure_ascii=False, separators=(",", ":")).encode()
    if hashlib.sha256(raw).hexdigest() != CACHE_SHA256[name]:
        raise ValueError(f"Unexpected data in {path}")
    if not path.exists():
        path.write_bytes(raw)
    return json.loads(raw)


class Graph:
    def __init__(self):
        self.ids, self.facts = {}, set()

    def add(self, source, relation, target):
        u = self.ids.setdefault(source, len(self.ids))
        v = self.ids.setdefault(target, len(self.ids))
        self.facts.add((u, relation, v))

    def export(self, name, schemas):
        edges = {tuple(sorted((u, v))) for u, _, v in self.facts}
        if len(self.ids) > 350 or len(edges) > 600:
            raise ValueError("Panel exceeds graph budget")
        heads = None
        for first, second in schemas:
            starts = [(u, v) for u, rel, v in self.facts if rel == first]
            ends = [(v, w) for v, rel, w in self.facts if rel == second]
            subjects = {u for u, _ in starts}
            if (len(starts) != len(subjects) or len(ends) != len(dict(ends))
                    or not {v for _, v in starts} <= dict(ends).keys()
                    or (heads is not None and heads != subjects) or len(subjects) < 25):
                raise ValueError(f"Expected single-valued chains for {first}, {second}")
            heads = subjects
        payload = {"name": name, "facts": sorted(self.facts), "schemas": schemas}
        (OUT / f"{name}.json").write_bytes((json.dumps(payload) + "\n").encode())
        # Keep the reverse mapping out of the model inputs.
        (CACHE / f"{name}.nodes").write_bytes(json.dumps(list(self.ids)).encode())
        print(name, "nodes", len(self.ids), "edges", len(edges), "subjects", len(heads),
              "queries", len(heads) * len(schemas))


def openflights(data):
    g = Graph()
    airports = {row[0]: (row[4], row[3]) for row in csv.reader(data["airports"])}
    for _, _, src, u, dst, v, _, _, _ in csv.reader(data["routes"]):
        if (airports[u][0], airports[v][0]) != (src, dst) or u == v:
            raise ValueError("Invalid airport mapping")
        route = ("route", u, v)
        g.add(route, "departs", ("airport", u))
        g.add(route, "arrives", ("airport", v))
        for airport_id in (u, v):
            g.add(("airport", airport_id), "country", ("country", airports[airport_id][1]))
    g.export("openflights", [["departs", "country"], ["arrives", "country"]])


def field(text, key):
    # These pinned YAML files only use plain identifier scalars for the fields we need.
    matches = re.findall(r"^ *" + key + r": ([a-z0-9-]+)$", text, re.M)
    if len(matches) != 1:
        raise ValueError(f"Bad scalar: {key}")
    return matches[0]


def f1db(files):
    g = Graph()
    for path, results in files.items():
        if not path.endswith("/race-results.yml"):
            continue
        meta = files[path.replace("/race-results.yml", "/race.yml")]
        race = ("race", field(meta, "id"))
        g.add(race, "circuit", ("circuit", field(meta, "circuitId")))
        entries = re.split(r"^- position: ", results, flags=re.M)[1:]
        if len(entries) != 20:
            raise ValueError(f"Unexpected field size: {path}")
        for row in entries:
            driver = ("driver", field(row, "driverId"))
            team = ("constructor", field(row, "constructorId"))
            engine = ("engine", field(row, "engineManufacturerId"))
            result = ("result", race[1], driver[1])
            g.add(result, "driver", driver)
            g.add(result, "entered_by", team)
            g.add(result, "race", race)
            g.add(team, "engine_supplier", engine)
    g.export("f1db", [["entered_by", "engine_supplier"], ["race", "circuit"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Require a verified local cache")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    openflights(load("openflights", extract_openflights, args.offline))
    f1db(load("f1db", extract_f1db, args.offline))

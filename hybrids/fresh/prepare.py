"""Recreate and compare three held-out typed projections. No labels or scores."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import csv
import json
import re
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / "inputs.json").read_bytes())


def fetch(panel, cache):
    spec = SOURCES[panel]
    out = {}
    for filename, digest in spec["files"].items():
        local = cache / panel / filename
        if local.exists():
            data = local.read_bytes()
        else:
            url = f'https://raw.githubusercontent.com/{spec["repo"]}/{spec["revision"]}/{filename}'
            with urlopen(url, timeout=90) as response:
                data = response.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"{filename}: input digest mismatch")
        if not local.exists():
            local.parent.mkdir(exist_ok=True, parents=True)
            local.write_bytes(data)
        out[filename] = data.decode("utf8")
    return out


def key(x):
    return sha256(str(x).encode("utf-8")).hexdigest()


def mdn(files):
    releases = {b: json.loads(files[f"browsers/{b}.json"])["browsers"][b]["releases"]
                for b in ("chrome", "firefox")}
    candidates = {}
    for path in sorted(p for p in files if p.startswith("api/")):
        interface = Path(path).stem
        for member, spec in json.loads(files[path])["api"][interface].items():
            support = spec.get("__compat", {}).get("support", {})
            links = []
            for browser, release in releases.items():
                entry = support.get(browser)
                if not isinstance(entry, dict) or set(entry) & {
                    "flags", "prefix", "alternative_name", "partial_implementation", "version_removed"
                }:
                    break
                version = entry.get("version_added")
                date = release.get(version, {}).get("release_date")
                if not date or not "2011-01-01" <= date <= "2025-12-31":
                    break
                v = browser+"#"+version
                links.append((browser, v, date[:4]))
            if len(links)==2:
                candidates[interface+"."+member] = interface, links
    facts = set()
    for feature in sorted(candidates, key=key)[:120]:
        interface, links = candidates[feature]
        facts.add((feature, "member_of", "api:"+interface))
        for browser, v, year in links:
            facts.add((feature, browser+"_added", v))
            facts.add((v, "released_in", "year:"+year))
    return facts, [(b+"_added", "released_in") for b in releases]


def chess(files):
    choices = {}
    for fname in sorted(files):
        for r in csv.DictReader(files[fname].splitlines(), delimiter="\t"):
            moves = tuple(m for m in r["pgn"].split() if not m.endswith("."))
            if len(moves)>=6:
                choices[r["pgn"]] = (moves, r["eco"], r["name"].split(":")[0])
    counts = Counter(m[:4] for m,_,_ in choices.values())
    candidates = [s for s,(m,_,_) in choices.items() if counts[m[:4]]>=5]
    facts = set()
    for pgn in sorted(candidates,key=key)[:120]:
        moves, eco, family = choices[pgn]
        v = "prefix:"+" ".join(moves[:4])
        facts.update([(pgn,"starts_with",v), (v,"black_first","san:"+moves[1]),
                      (v,"black_second","san:"+moves[3]), (pgn,"family","family:"+family),
                      (pgn,"eco_group","eco:"+eco[:2])])
    return facts, [("starts_with","black_first"), ("starts_with","black_second")]


def read_table(sql, table):
    """Parse only the literal values in the pinned album and track records."""
    in_table = False
    for line in sql.splitlines():
        if line.startswith("INSERT INTO ["):
            in_table = line.startswith("INSERT INTO ["+table+"] ")
            continue
        if not in_table:
            continue
        record = line.strip()
        if not record.startswith("(") or record[-2:] not in ("),", ");"):
            raise ValueError(f"unexpected {table} row")
        yield next(csv.reader([record[1:-2]], quotechar="'", skipinitialspace=True))
        in_table = not record.endswith(";")


def chinook(files):
    sql, = files.values()
    albums = {album: artist for album,title,artist in read_table(sql,"Album")}
    tracks = defaultdict(dict)
    for t,title,a,media,genre,composer,ms,size,price in read_table(sql,"Track"):
        if media!="3" and genre not in {"18","19","20","21","22"}:
            tracks[a][t] = (genre,composer)
    by_artist = defaultdict(list)
    for album in tracks:
        if len(tracks[album])>=4:
            by_artist[albums[album]].append(album)
    eligible = [a for a in by_artist if len(by_artist[a])>=2]
    selected = {}
    for artist in sorted(eligible,key=key)[:22]:
        for album in sorted(by_artist[artist],key=key)[:2]:
            size = 2+int(key(album),16)%3
            for t in sorted(tracks[album],key=key)[:size]:
                selected[t] = (album, artist, *tracks[album][t])
    repeats = Counter(row[-1] for row in selected.values())
    facts = set()
    for t,(a,artist,genre,composer) in selected.items():
        facts.update([("track:"+t,"on","album:"+a),("album:"+a,"credited_to","artist:"+artist),
                      ("track:"+t,"genre","genre:"+genre)])
        if composer!="NULL" and composer.strip() and repeats[composer]>=2:
            facts.add(("track:"+t,"composer_text","credit:"+composer))
    return facts, [("on","credited_to")]


def projection(panel, cache):
    builder = {"mdn":mdn,"chess":chess,"chinook":chinook}[panel]
    facts, schemas = builder(fetch(panel,cache))
    nodes = sorted({n for u,_,v in facts for n in (u,v)},key=key)
    idx = {x:i for i,x in enumerate(nodes)}
    packed = sorted((idx[u],r,idx[v]) for u,r,v in facts)
    assert all(u!=v for u,r,v in packed)
    obj = dict(name=panel,facts=packed,schemas=sorted(schemas))
    return (json.dumps(obj,separators=(",",":"))+"\n").encode()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=HERE.parents[1]/"build"/"hybrids"/"fresh")
    args = parser.parse_args()
    for name in SOURCES:
        data = projection(name,args.cache)
        if data != (HERE/name/(name+".json")).read_bytes():
            raise ValueError(name+" projection differs from frozen copy")
        print(name,sha256(data).hexdigest())

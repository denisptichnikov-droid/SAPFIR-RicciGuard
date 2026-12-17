"""Check the frozen Royal92 projection, optionally against a local GEDCOM file."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
DIGESTS = {
    "roles.json": "dcb3bddf9d655df312ad560f8e91cc58ab234a021eaf5214ca3ddde9d3e5fdc0",
    "triples.json": "2faf29b3156ffc05f935d0ca6ea15a0245fd74289f16e41039d6a1b8090b5e5d",
}


def check_file(name):
    data = json.loads((HERE / name).read_bytes())
    encoded = json.dumps(data, separators=(",", ":")).encode()
    if sha256(encoded).hexdigest() != DIGESTS[name]:
        raise ValueError(f"{name} has changed")
    return data


def parse_gedcom(source):
    # The identifier and relationship tags are ASCII even if the names are not.
    text = source.read_bytes().decode("latin-1").replace("\r\n","\n").replace("\r","\n")
    items = re.split(r"^0\s+@I(\d+)@\s+INDI[ \t]*$", text, flags=re.MULTILINE)
    ids = list(map(int,items[1::2]))
    if ids[:88] != list(range(1,89)):
        raise ValueError("Expected the original record order, with at least I1 through I88")
    roles = []
    for i, block in zip(ids[:87],items[2::2]):
        sex, = re.findall(r"^1 SEX ([MF])[ \t]*$",block,re.MULTILINE)
        links = [list(map(int,re.findall(fr"^1 {tag} @F(\d+)@[ \t]*$",block,re.MULTILINE)))
                 for tag in ("FAMS","FAMC")]
        roles.append([i,sex,*links])
    return roles


def project(roles):
    sex_lookup = {i:sex for i,sex,_,_ in roles}
    parents, children = defaultdict(set), defaultdict(set)
    for i,sex,adult,young in roles:
        for f in adult:
            parents[f].add(i)
        for f in young:
            children[f].add(i)
    out = set()
    for f, adults in parents.items():
        if len(adults)>2 or adults & children[f]:
            raise ValueError(f"Inconsistent roles for family {f}")
        for p in adults:
            for q in adults-{p}:
                out.add((p,"spouse",q))
            for z in children[f]:
                out.add((p,"child",z))
                out.add((z,{"M":"father","F":"mother"}[sex_lookup[p]],p))
    return [list(t) for t in sorted(out)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,help="Local copy of royal92.ged")
    parser.add_argument("--export",type=Path,help="Optional new JSON output file")
    args = parser.parse_args()
    roles = check_file("roles.json")
    if args.source and parse_gedcom(args.source)!=roles:
        raise ValueError("Raw records differ from the frozen source excerpt")
    facts = project(roles)
    if facts != check_file("triples.json"):
        raise ValueError("The projection differs from triples.json")
    print("Royal92",len(roles),"nodes",len(facts),"facts",Counter(r for _,r,_ in facts))
    if args.export:
        with args.export.open("x",encoding="utf-8",newline="\n") as f:
            f.write("[\n  "+",\n  ".join(json.dumps(t,separators=(",",":")) for t in facts)+"\n]\n")


if __name__ == "__main__":
    main()

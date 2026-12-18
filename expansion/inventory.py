"""Print or check the seven typed graphs without scoring the two reserve sources."""
import argparse
import csv
from collections import Counter

import networkx as nx

from expansion import cases
from expansion.benchmark import write


def inventory():
    for panel in (*cases.PANELS, *cases.WEBKB):
        facts, qs = cases.load(panel)
        g = cases.graph(facts)
        reuse = Counter((v, s, z) for (u,r,s), (v,z) in qs.items())
        yield dict(panel=panel, stage="development" if panel in cases.PANELS else "transfer",
                   family="WebKB" if panel in cases.WEBKB else panel,
                   nodes=len(g), facts=len(facts), edges=g.size(), components=nx.number_connected_components(g),
                   bridges=len(list(nx.bridges(g))), questions=len(qs),
                   distinct_starts=len({u for u,r,s in qs}), distinct_last_facts=len(reuse),
                   max_reuse=max(reuse.values()), sha256=cases.SOURCE_SHA256[panel])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Update the inventory")
    path = cases.ROOT / "expansion" / "inventory.csv"
    rows = list(inventory())
    if parser.parse_args().write:
        write(path, rows)
    with path.open(encoding="utf-8", newline="") as file:
        expected = list(csv.DictReader(file))
    if [{k:str(v) for k,v in row.items()} for row in rows] != expected:
        raise ValueError("graph inventory differs from the frozen version")
    print("verified graphs", len(rows), "two-step questions", sum(r["questions"] for r in rows))


if __name__ == "__main__":
    main()

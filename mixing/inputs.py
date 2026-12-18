"""Frozen projections, also usable from local preparation caches."""
from hashlib import sha256
import json
from pathlib import Path

from expansion import cases as c

HERE = Path(__file__).resolve().parent
CACHE = c.ROOT / "build" / "mixing"
OLD = (*c.PANELS,*c.WEBKB)
CHECK = {"flare":"60dadbfc032ea7534b3c42ca85bfef92d7d50282476bbac1cd7f35d8e9182fa5",
         "sport":"ee0a226cde35411d5186117da906acdd491d9bbf8ac6f6aa11059a11d92488f6",
         "world":"cae1ff9425514c34791f14ca2cf1fe226bc1aec8d91dfbfbe0aaed1494b4b578"}
NEW = tuple(CHECK)
ALL = (*OLD,*NEW)


def load(panel):
    if panel in OLD:
        return c.load(panel)
    path = (c.CACHE/"flare"/"reserve.json" if panel=="flare" else
            CACHE/"graphs"/(panel+".json"))
    if not path.exists():
        path = HERE/panel/(panel+".json")
    b = path.read_bytes()
    if sha256(b).hexdigest()!=CHECK[panel]:
        raise ValueError(f"mismatched input {path}")
    obj = json.loads(b)
    assert obj["name"]==panel
    facts = sorted(map(tuple,obj["facts"]))
    assert all(x!=y for x,r,y in facts) and len(facts)==len(set(facts))
    return facts, c.questions(facts,obj["schemas"])

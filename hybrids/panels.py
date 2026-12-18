"""Frozen inputs. See individual source notes for projection and provenance."""
import json
from hashlib import sha256
from pathlib import Path
from expansion import cases as c
from mixing import inputs as prior

HERE = Path(__file__).resolve().parent
OLD = prior.ALL
CHECK = {
    "chess":"a000460822449b75902d356189526bab3020b2bc50d34b1302368a90102e060f",
    "chinook":"734a485869b62cbfdf2ebe6c1516521d6ff8959e01ee6ae834658e6caedd1ce5",
    "mdn":"9e6b331ae0901bfe93a4635dfb67c512184586249498588546397f6b0fdd2a68",
    "mpg":"a3eca93f46f22e0b6de5eb7c1893ec8c11e81de0ef103a0340c1fff7d2f4514e",
    "linguist":"03ce24d3ffc4b334334c219e837bc1ec65f16b8f605116a76c3aef7f14d7ad87",
}
NEW = tuple(CHECK)
ALL = (*OLD,*NEW)
SEEDS = tuple(range(48101,48109))


def load(name):
    if name in OLD:
        return prior.load(name)
    group = "extra" if name in ("mpg","linguist") else "fresh"
    b = (HERE/group/name/(name+".json")).read_bytes()
    if sha256(b).hexdigest()!=CHECK[name]:
        raise ValueError(f"{name} projection changed")
    obj = json.loads(b)
    facts = sorted(map(tuple,obj["facts"]))
    assert obj["name"]==name and len(facts)==len(set(facts))
    assert all(x!=y for x,r,y in facts)
    return facts,c.questions(facts,obj["schemas"])

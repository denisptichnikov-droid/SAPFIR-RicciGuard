"""Fixed projections and paired perturbations for HYBRID4_PROTOCOL.md."""
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import random

from external import DATA, OUT as PRIOR, graph

OUT = PRIOR.parent / "hybrid4"
DATASETS = ("heldwiki", "kinship", "media", "nobel")
SEEDS = range(15001,15013)
SCHEMAS = {
    "kinship": (list(product(("father","mother"), repeat=2)),
        [("child","father"),("child","mother"),("child","child"),("father","child"),("mother","child")]),
    "media": ([("scored_in","played_at"),("scored_in","on_day"),("credited_to","drawn_into"),
               ("played_at","in_city")],[("scored_in","participant"),("participant","drawn_into")]),
    "nobel": ([("award","year"),("affiliation","city")],[("recipient","birth_year"),("recipient","affiliation")])
}


def index(facts, labels=None):
    ix = defaultdict(set)
    for u,r,v in facts:
        if labels is None or labels[u]==labels[v]:
            ix[u,r].add(v)
    return ix


def paths(ix, key):
    u,r,s = key
    return sorted({(v,z) for v in ix.get((u,r),()) for z in ix.get((v,s),())})


def dataset(name):
    """Queries are distinct (subject, first relation, second relation) keys."""
    base = DATA/name
    if name=="heldwiki":
        rows = [json.loads(x) for x in (base/"evidence.jsonl").read_text(encoding="utf-8").splitlines()]
        prior = {json.loads(x)[1] for x in (DATA/"twowiki"/"evidence.jsonl").read_text().splitlines()}
        assert not {x[1] for x in rows}.intersection(prior)
        old = set(dict(json.loads((base/"overlap.json").read_text())))
        facts = sorted({tuple(t) for *_,ts in rows for t in ts})
        primary = set()
        for _,_,flag,ts in rows:
            if flag:
                (u,r,v),(a,s,z) = ts
                assert v==a
                if old.isdisjoint([u,v,z]):
                    primary.add((u,r,s))
        queries = primary.copy()
    else:
        facts = sorted({tuple(t) for t in json.loads((base/"triples.json").read_text(encoding="utf-8"))})
        main,extra = SCHEMAS[name]
        primary = {(u,r,s) for u,p,v in facts for r,s in main if p==r}
        queries = primary.union((u,r,s) for u,p,v in facts for r,s in extra if p==r)
    assert all(u!=v for u,r,v in facts)
    ix = index(facts)
    gold = {k:sorted({z for v,z in paths(ix,k)}) for k in sorted(queries) if paths(ix,k)}
    targets = []
    for key in sorted(primary.intersection(gold)):
        u,r,s = key
        if len(ix[u,r])==len(gold[key])==1:
            v,z = paths(ix,key)[0]
            if len({u,v,z})==3:
                targets.append((u,r,v,s,z))
    return facts, gold, targets


def plan(g, candidates, seed):
    """Three distinct targets per cycle. No scores or partition used."""
    rng = random.Random(seed)
    ids = sorted(g)
    rng.shuffle(ids)
    rename = dict(zip(sorted(g),ids))
    pool = list(candidates)
    rng.shuffle(pool)
    by_type = defaultdict(list)
    for c in pool:
        by_type[c[1],c[3]].append(c)
    used = set()
    groups = []
    def compatible(c, group):
        u,_,v,_,z = c
        return u not in used and v not in used and all(
            {u,v}.isdisjoint((a,b)) and z!=w and not g.has_edge(u,b) and not g.has_edge(a,v)
            for a,_,b,_,w in group)
    for c in pool:
        if not compatible(c,()):
            continue
        group = [c]
        for x in by_type[c[1],c[3]]:
            if compatible(x,group):
                group.append(x)
            if len(group)==3:
                break
        if len(group)==3:
            groups.append(group)
            for u,_,v,_,_ in group:
                used.update([u,v])
            if len(groups)>=16:
                break
    assert groups
    cyclic, single = [],[]
    sources = {c[0] for group in groups for c in group}
    focus = []
    for group in groups:
        for i,(u,r,v,s,z) in enumerate(group):
            choices = sorted({b for a,_,b,_,w in by_type[r,s] if b not in sources and w!=z and b not in g[u]})
            cyclic.append((u,r,group[(i+1)%3][2]))
            single.append((u,r,rng.choice(choices)))
            focus.append((u,r,s))
    assert len(set(focus))==len(focus)
    return rename, focus, {"cycle":cyclic,"random":single}


def instance(data,seed):
    facts,gold,candidates = data
    g = graph(facts)
    remap, focus, edits = plan(g,candidates,seed)
    inverse = {v:k for k,v in remap.items()}
    def convert(ts):
        return [(remap[u],r,remap[v]) for u,r,v in ts]
    clean = convert(facts)
    keys = [(remap[u],r,s) for u,r,s in gold]
    answers = [sorted(remap[z] for z in zz) for zz in gold.values()]
    lookup = {k:i for i,k in enumerate(gold)}
    focus = [lookup[k] for k in focus]
    changed = {m:convert(add) for m,add in edits.items()}
    for mode,extra in changed.items():
        h = graph(clean+extra)
        assert len(h.edges)==len(g.edges)+len(extra)
        table = index(clean+extra)
        original = index(clean)
        for i in focus:
            q = keys[i]
            pairs = paths(table,q)
            assert len(pairs)==len({z for v,z in pairs})==2
            assert set(answers[i]) < {z for v,z in pairs}
            if mode=="cycle":
                v0 = paths(original,q)[0][0]
                assert h.degree[v0]==g.degree[inverse[v0]]+1
    return clean,keys,answers,focus,changed


if __name__=="__main__":
    for d in DATASETS:
        f,answers,eligible = data = dataset(d)
        print(d,len(f),len(answers),sum(len(z)>1 for z in answers.values()),len(eligible),
              [len(instance(data,s)[3]) for s in SEEDS])

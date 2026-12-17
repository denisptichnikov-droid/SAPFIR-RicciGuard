"""Check the frozen snapshots. Optional argv[1] = unmodified train JSON/JSONL."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "twowiki" / "evidence.jsonl"
NEW = HERE / "evidence.jsonl"
MAP = HERE / "overlap.json"


def stored(path, digest):
    data = path.read_bytes().replace(b"\r\n",b"\n")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path.name}: snapshot checksum differs")
    return [json.loads(line) for line in data.splitlines()]


def rebuild(rows, fixture):
    """Reuse the reviewed sample mask. Entity IDs are local to each snapshot."""
    ids = {}
    out = []
    for pos, qid, _, _ in fixture:
        rec = rows[qid]
        tri = rec["evidences"]
        flag = (rec["type"]=="compositional" and len(tri)==2
                and tri[0][2]==tri[1][0] and tri[1][2]==rec["answer"])
        edges = [[ids.setdefault(u,len(ids)), r, ids.setdefault(v,len(ids))] for u,r,v in tri]
        out.append([pos,qid,int(flag),edges])
    if out != fixture:
        bad = [row[0] for row,x in zip(out,fixture) if row != x]
        raise ValueError(f"Mismatch in {len(bad)} positions, first affected rows {bad[:8]}")
    return ids


def verify():
    old = stored(OLD,"2b796fc0020948de13126d2441b834d02ab89b105279f8567e1614fa559d2246")
    new = stored(NEW,"df07295804e841de60b8630e8b3eb78fe1c67b1f8656ff736bd404731d426d4f")
    pairs, = stored(MAP,"a1b25d76fd7915e07476da159379fd2001f4289a075b091914500cd2d74abbce")
    assert len({x[1] for x in old+new}) == len(old)+len(new) == 1465
    assert len(new)==len({x[0] for x in new})==977 and all(500<=x[0]<1500 for x in new)
    assert len(pairs)==len(dict(pairs))==len({o for _,o in pairs})==182
    old_ids = {o:n for n,o in pairs}
    seen = set(dict(pairs))
    prior = {(old_ids[u],r,old_ids[v]) for *_,ts in old for u,r,v in ts if u in old_ids and v in old_ids}
    faces = {tuple(t) for *_,ts in new for t in ts}
    assert len({v for t in faces for v in t[::2]}) == 3021
    assert len(faces) == 2288 and len(faces & prior)==38
    q = [ts for _,_,flag,ts in new if flag]
    assert len(q)==len({tuple(map(tuple,t)) for t in q})==452
    assert all(len(ts)==2 and ts[0][2]==ts[1][0] for ts in q)
    old_queries = [ts for _,_,flag,ts in old if flag]
    shared_q = {tuple((old_ids[u],r,old_ids[v]) for u,r,v in ts) for ts in old_queries
                if all(x in old_ids for edge in ts for x in edge[::2])}
    assert all(tuple(map(tuple,ts)) not in shared_q for ts in q)
    assert sum(not any(x in seen for t in ts for x in t[::2]) for ts in q)==274
    assert sum(any(tuple(edge) in prior for edge in ts) for ts in q)==18
    print("977 new IDs, 452 queries, 274 queries with all-new entities. Checksums verified.")
    return old,new,pairs


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O.")
    old,new,pairs=verify()
    if len(sys.argv)>1:
        text=Path(sys.argv[1]).read_text(encoding="utf-8-sig")
        raw=json.loads(text) if text.lstrip().startswith("[") else [json.loads(line) for line in text.splitlines()]
        wanted={x[1] for x in old+new}
        rows={r.get("id",r.get("_id")):r for r in raw if r.get("id",r.get("_id")) in wanted}
        if set(rows)!=wanted:
            raise ValueError(f"Expected {len(wanted)} IDs, found {len(rows)}")
        a,b=rebuild(rows,old),rebuild(rows,new)
        assert pairs==[[n,a[s]] for s,n in b.items() if s in a]
        print("Both projections and overlap reconstructed exactly from the supplied data.")

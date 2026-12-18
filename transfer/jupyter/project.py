"""Extract a new anonymous Jupyter graph from public distribution metadata."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEMAS = [[r,s] for r in ("issuer","required") for s in ("major","minor","python_spec")]

def collect():
    """Only public dependency names, versions and normalized Python constraints."""
    from importlib.metadata import distribution
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.utils import canonicalize_name
    from packaging.version import Version
    env = dict(os_name="nt", sys_platform="win32", platform_system="Windows",
               platform_machine="AMD64", implementation_name="cpython",
               implementation_version="3.14.0", platform_python_implementation="CPython",
               python_version="3.14", python_full_version="3.14.0", extra="")
    todo = ["jupyter"]
    records = {}
    while todo:
        u = todo.pop()
        if u in records:
            continue
        d = distribution(u)
        if d.read_text("direct_url.json"):
            raise ValueError("Non-index distribution")
        v = Version(d.version)
        if v.local is not None or len(v.release) < 2:
            raise ValueError("Unexpected release format")
        needed = set()
        for req in map(Requirement, d.requires or ()):
            if not req.marker or req.marker.evaluate(env):
                if req.url:
                    raise ValueError("Direct URL")
                needed.add(canonicalize_name(req.name))
        spec = str(SpecifierSet(d.metadata.get("Requires-Python","")))
        records[u] = {"version":str(v), "python_spec":spec, "required":sorted(needed)}
        todo.extend(sorted(needed))
    return records

def project(data):
    facts = set()
    for u, row in sorted(data.items()):
        node = "pkg:"+u
        major, minor = row["version"].split(".")[:2]
        for r, value in (("major",major), ("minor",minor), ("python_spec",row["python_spec"])):
            if value:
                facts.add((node, r, r+":"+value))
        for v in row["required"]:
            if v not in data or v == u:
                raise ValueError("Bad dependency")
            link = "dep:"+u+">"+v
            facts.add((link, "issuer", node))
            facts.add((link, "required", "pkg:"+v))
    return sorted(facts)

def main():
    facts = project(collect())
    nodes = sorted({x for u,_,v in facts for x in (u,v)})
    ids = {x:i for i,x in enumerate(nodes)}
    panel = dict(name="jupyter", schemas=SCHEMAS,
                 facts=sorted((ids[u],r,ids[v]) for u,r,v in facts))
    raw = (json.dumps(panel,separators=(",",":"))+"\n").encode()
    (HERE/"jupyter_local.json").write_bytes(raw)
    print("JSON SHA256", hashlib.sha256(raw).hexdigest())

if __name__ == "__main__":
    main()

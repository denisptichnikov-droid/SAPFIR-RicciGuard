"""End-to-end CPU interface smoke test using only illustrative texts."""
from pathlib import Path
import tempfile
import json
import subprocess
import sys

def main():
    root=Path(__file__).parent
    articles=[
        {"title":"Dawn Vale","text":"Dawn Vale wrote the book The Teal Telescope."},
        {"title":"The Teal Telescope","text":"The Teal Telescope was first published in 1946."},
    ]+[{"title":"Map entry "+str(i),"text":f"Survey section {i} describes an island and its northern shore."}
       for i in range(72)]
    with tempfile.TemporaryDirectory() as d:
        corpus=Path(d)/"corpus.jsonl"
        corpus.write_text("".join(json.dumps(a)+"\n" for a in articles),encoding="utf-8")
        raw=subprocess.check_output([sys.executable,str(root/"portable23.py"),str(corpus),
            "In what year was the book by Dawn Vale first published?"])
        payload=json.loads(raw)
        docs=payload["documents"]
        assert payload["context_token_cap"]==1024 and payload["complete_prefix"]==5
        assert len(docs)==len({r["index"] for r in docs})==5
        for r in docs:
            assert r==dict(articles[r["index"]],index=r["index"])
        print("CLI_RANKS",[r["index"] for r in docs])
        assert {0,1}<={r["index"] for r in docs}

if __name__=="__main__":
    main()

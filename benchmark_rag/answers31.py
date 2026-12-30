"""Cross-check every context with the reader, archive only anonymized scores."""
from pathlib import Path
import shutil,zipfile
from stats31 import analyze
from emit22 import emit
import json

root=Path("result")
if __name__=="__main__":
    src=Path("benchmark_rag/results31")
    root.mkdir(exist_ok=True)
    for f in src.glob("r31_*.npz"):
        shutil.copyfile(f,root/f.name)
    files=sorted(root.glob('scores-*-ours-*.csv'))
    assert len(files)==18
    table=analyze(root)
    assert table["reader"]
    out=Path('answers31.zip')
    with zipfile.ZipFile(out,"w") as h:
        for f in files:
            h.writestr(zipfile.ZipInfo(f.name),f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    p=Path("complete31.json")
    p.write_text(json.dumps(table,sort_keys=True,separators=(',',':'))+"\n")
    emit(out)
    emit(p)

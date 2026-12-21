"""Write short ASCII transport records to preserve anonymous CI tables in git."""
from pathlib import Path
import base64
import hashlib
import sys
import zipfile


def emit(p):
    data=p.read_bytes()
    print("DIGEST",p.name,len(data),hashlib.sha256(data).hexdigest())
    s=base64.b64encode(data).decode()
    for i in range(0,len(s),3500):
        print("DATA64",p.name,i,s[i:i+3500])

if __name__=="__main__":
    a,b=map(Path,sys.argv[1:3])
    dest=Path(sys.argv[3])
    with zipfile.ZipFile(dest,"w") as z:
        for p in sorted(a.rglob("*")):
            if p.is_file() and p.suffix in (".csv",".json"):
                z.writestr(zipfile.ZipInfo(p.relative_to(a).as_posix()),p.read_bytes(),
                           compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    for p in sorted(b.glob("*.csv")):
        emit(p)
    emit(dest)

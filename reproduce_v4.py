"""Reproduce the v0.4.0 tables from the released projections, with no external API."""
import os
from pathlib import Path
import subprocess
import sys
import argparse

ROOT = Path(__file__).resolve().parent
ENV = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")


def run(*args):
    print("Running", *args, flush=True)
    subprocess.run([sys.executable,*args], cwd=ROOT, env=ENV, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part",choices=("partition","hybrid","all"),default="all")
    args = parser.parse_args()
    for path in ("geo/rebuild_geo.py","heldwiki/check.py","media/project.py","kinship/rebuild.py",
                 "crowd/rebuild.py","nobel/project.py"):
        run("data/"+path)
    run("data/hotpot/build.py","--check")
    if args.part in ("partition","all"):
        run("-m", "unittest", "-v", "tests.test_multiscale", "tests.test_multi_metrics")
        for d in ("twowiki","geo","hotpot"):
            run("external.py",d,"base")
        run("multi_run.py")
        run("multi_summary.py")
        run("draw_curves.py")
    if args.part in ("hybrid","all"):
        run("hybrid4.py")
        run("crowd_check.py")
        run("-m", "unittest", "-v", "tests.test_hybrid4")


if __name__=="__main__":
    main()

"""Predefined consecutive extra seeds for the Microsoft test graph. Run from repository root."""
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path.cwd()))
import graphrag_surgery as graph

FRESH = range(25013,25025)

def evaluate(seeds, dest, clean):
    graph.SEEDS = seeds
    graph.OUT = dest
    dest.mkdir(exist_ok=True, parents=True)
    rows = []
    for seed in seeds:
        start = time.perf_counter()
        rows.extend(graph.run(seed, clean))
        print(f"seed {seed} in {time.perf_counter()-start:.3f}s", flush=True)
    graph.save("runs.csv",rows)
    graph.save("summary.csv",list(graph.summary(rows)))

if __name__ == "__main__":
    start = time.perf_counter()
    clean = graph.scores(graph.graph_data()[0])
    print(f"clean scores in {time.perf_counter()-start:.3f}s", flush=True)
    old = graph.SEEDS
    evaluate(FRESH,Path(__file__).resolve().parent,clean)
    if "--reproduce" in sys.argv:
        evaluate(old,Path(__file__).resolve().parent / "original",clean)

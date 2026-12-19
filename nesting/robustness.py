"""Descriptive leave-one-seed-out ranges for exact-size standardization."""
import numpy as np
from audit import METHODS, SEEDS, write
from common import standardize


def run():
    rows = []
    for g in "ABC":
        p = {m: [np.load(f"labels/{g}{m}{s}.npz")["labels"].astype(np.int64)
                 for s in SEEDS] for m in METHODS}
        for methods in ["UR", "URG", METHODS]:
            for seed in SEEDS:
                t = standardize(p, methods, omit=seed)
                for m in methods:
                    if m != "R":
                        rows.append(dict(graph=g, methods=methods, omitted=seed, baseline=m,
                                         left=t[m]["h90"], right=t["R"]["h90"],
                                         delta=t["R"]["h90"]-t[m]["h90"]))
    write("leave_one_out", rows)


if __name__ == "__main__":
    run()

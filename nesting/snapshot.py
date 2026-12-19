"""Save/reload the purely numeric audit inputs. Never deserialize pickle objects."""
from pathlib import Path
import sys
import numpy as np
from audit import METHODS, SEEDS

ROOT = Path(__file__).resolve().parent / "inputs"


def pack(tag):
    data = {}
    for method in METHODS:
        for seed in SEEDS:
            name = f"{tag}{method}{seed}"
            data[name] = np.load(f"labels/{name}.npz")["labels"]
    with np.load(f"holdout/{tag}.npz") as graph:
        for key in ["truth", "und", "held"]:
            data[key] = graph[key]
    with np.load(f"graphs/{tag}.npz") as train:
        for key in ["truth", "und"]:
            np.testing.assert_array_equal(train[key], data[key])
    for key, arr in data.items():
        assert arr.dtype.kind in "iu" and 0 <= arr.min() <= arr.max() < 65536
        data[key] = arr.astype("<u2")
    ROOT.mkdir(exist_ok=True)
    np.savez_compressed(ROOT / f"{tag}.npz", **data)


def restore(tag):
    with np.load(ROOT / f"{tag}.npz", allow_pickle=False) as raw:
        data = {key: raw[key].astype(np.int64) for key in raw.files}
    for path in ["labels", "graphs", "holdout"]:
        Path(path).mkdir(exist_ok=True)
    save(Path(f"graphs/{tag}.npz"), und=data["und"], truth=data["truth"])
    save(Path(f"holdout/{tag}.npz"), und=data["und"], truth=data["truth"], held=data["held"])
    for m in METHODS:
        for seed in SEEDS:
            name = f"{tag}{m}{seed}"
            save(Path(f"labels/{name}.npz"), labels=data[name])


def save(path, **arrays):
    if path.exists():
        with np.load(path, allow_pickle=False) as original:
            for k, v in arrays.items():
                np.testing.assert_array_equal(original[k], v)
    else:
        np.savez_compressed(path, **arrays)


if __name__ == "__main__":
    action = {"pack": pack, "restore": restore}[sys.argv[1]]
    for graph in sys.argv[2] if len(sys.argv) > 2 else "ABC":
        action(graph)

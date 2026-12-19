"""Independently recover the protocol 4 withheld arrows using the full cache."""
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from reconstruct import chunks, clust, reference, share


def recover(tag):
    names, arrows, labels = chunks.chunk(tag)
    n = len(names)
    a = np.array(arrows, dtype=np.int64)
    test = np.zeros(len(a), dtype=bool)
    test[np.random.default_rng(clust.HIDE_SEED).choice(len(a), len(a)//10, replace=False)] = True
    train = a[~test]
    g = csr_matrix((np.ones(len(train)), tuple(train.T)), shape=(n, n))
    _, component = connected_components(g, directed=False)
    keep = component == np.bincount(component).argmax()
    renumber = np.where(keep, np.cumsum(keep)-1, -1)
    def subgraph(edges):
        mapped = renumber[edges]
        return mapped[(mapped >= 0).all(1)]
    und = np.unique(np.sort(subgraph(train), axis=1), axis=0)
    held = subgraph(a[test])
    truth = [np.unique(col, return_inverse=True)[1] for col in np.array(labels)[keep].T[1:]]
    degree = np.bincount(und.ravel())
    assert len(held) == reference(tag)["hidden_tests"]
    assert not (set(map(tuple, np.sort(held, axis=1))) & set(map(tuple, und)))
    share(tag+"E", und)
    share(tag+"T", np.vstack([*truth, degree]))
    share(tag+"H", held)
    np.savez_compressed(f"holdout/{tag}.npz", und=und, truth=truth, held=held)


if __name__ == "__main__":
    Path("holdout").mkdir(exist_ok=True)
    for tag in "ABC":
        recover(tag)

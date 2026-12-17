"""Check the frozen NetEaseCrowd projection. Optional comparison against local Parquet."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIGESTS = {
    "labels.json": "d56e3bfe8a0782aadc8f0fae79007972091b6184941d173dff71315685163059",
    "tasksets.json": "b983c893438031fb824366513d6f7e22dc51f7b85309ea5b5568a86579d8c6f8"
}


def project(records):
    """Match the first 1000 complete tasks in source order without sorting."""
    tasks, workers, labels, sets = {}, {}, [], []
    for row in records:
        u = row["taskId"]
        if u not in tasks:
            if len(tasks) == 1000:
                return labels, sets
            sets.append(int(row["tasksetId"]))
            tasks[u] = len(tasks)
        task = tasks[u]
        if task != len(sets)-1 or int(row["tasksetId"]) != sets[task] or int(row["capability"]) != 69:
            raise ValueError("Unexpected task order, task set, or capability")
        worker = workers.setdefault(row["workerId"], len(workers))
        labels.append([task, worker, int(row["answer"]), int(row["truth"])])
    raise ValueError("Need the first record of task 1001 to verify the boundary")


def read_parquet(path):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192):
        yield from batch.to_pylist()


def check(labels, sets):
    if len(labels) != 6007 or len(sets) != 1000:
        raise ValueError("Wrong number of annotations or tasks")
    groups, keys, truth = defaultdict(Counter), set(), {}
    for item, worker, answer, gold in labels:
        if not (0 <= item < 1000 and 0 <= worker < 158 and 0 <= answer <= 2 and 0 <= gold <= 2):
            raise ValueError("Invalid annotation")
        if (item,worker) in keys or truth.setdefault(item,gold) != gold:
            raise ValueError("Duplicate worker or inconsistent target")
        keys.add((item,worker))
        groups[item][answer] += 1
    if len(groups) != 1000 or len({w for _,w in keys}) != 158:
        raise ValueError("Unexpected number of distinct IDs")
    print("Items by number of votes",sorted(Counter(sum(x.values()) for x in groups.values()).items()))
    print("Items by number of candidate labels", sorted(Counter(map(len,groups.values())).items()))
    print("Tied pluralities",sum(list(v.values()).count(max(v.values()))>1 for v in groups.values()))
    print("Items by taskset", sorted(Counter(sets).items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, help="Local annotation.parquet. Requires pyarrow.")
    args = parser.parse_args()
    saved = []
    for file, digest in DIGESTS.items():
        data = (HERE/file).read_bytes().replace(b"\r\n",b"\n")
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"{file} changed")
        saved.append(json.loads(data))
    check(*saved)
    if args.parquet is not None:
        if project(read_parquet(args.parquet)) != tuple(saved):
            raise ValueError("Current upstream projection differs from the frozen snapshot.")
        print("Source projection matches the snapshot.")


if __name__ == "__main__":
    main()

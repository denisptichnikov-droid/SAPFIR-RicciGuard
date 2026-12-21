"""Question-disjoint MuSiQue-Ans and 2Wiki public-dev evaluation pools.

Run from the repository root. Each method indexes the entire shuffled corpus
via base.data(). All support/overlap fields are evaluation-only metadata.
Sources: StonyBrookNLP/musique (CC BY 4.0), Alab-NII/2wikimultihop
(Apache 2.0). The text itself stays in the runner's local corpus directory.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import unicodedata

from load_sets import REV, evidence, fetch, norm, prior


SEED = "20261222"
TW = "2wikimultihopqa"
SOURCES = {
    "musique": ("dgslibisey/MuSiQue", "763b65f844118a148e92bb88e7de5cb191b4c5dc",
                "musique_ans_v1.0_dev.jsonl",
                "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"),
    TW: ("xanhho/2WikiMultihopQA", "6ef4eb1bc94ca4a768bb86809fafe777ad795995",
         "dev.parquet",
         "c0d8b60b9026b728fb07ad74c5252a0f188f6942e8ba5c02df4dfa369502ea8d"),
}


def download(dataset):
    repo, rev, filename, digest = SOURCES[dataset]
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{filename}"
    raw = subprocess.check_output(["curl", "-fsSL", "--retry", "5", "--max-time", "300", url])
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"{repo} checksum mismatch")
    if dataset == "musique":
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if not all(q.get("answerable", True) for q in rows):
            raise ValueError("Expected answerable MuSiQue only")
        return rows
    import pyarrow.parquet as pq
    rows = pq.read_table(io.BytesIO(raw),
                         columns=["_id","question","answer","context","supporting_facts"]).to_pylist()
    for row in rows:
        for key in ("context", "supporting_facts"):
            if isinstance(row[key], str):
                row[key] = json.loads(row[key])
    return rows


def qid(row):
    raw = row.get("_id", row.get("id"))
    if raw is None or not str(raw).strip():
        raise ValueError("Missing query ID")
    return str(raw).strip()


def question_key(row):
    text = unicodedata.normalize("NFKC", row["question"]).casefold()
    key = re.sub(r"[\W_]+", " ", text).strip()
    if not key:
        raise ValueError("Missing question")
    return key


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def passages(row, dataset):
    if dataset == TW:
        for title, body in row["context"]:
            yield norm(title), norm(" ".join(body) if isinstance(body, list) else body)
    else:
        for p in row["paragraphs"]:
            yield norm(p["title"]), norm(p["paragraph_text"])


def groups(row, dataset):
    # Labels for 2Wiki are at title level. Do not select one arbitrarily
    # if several distinct versions of a gold paragraph occur in this row.
    if dataset == TW:
        by_title = defaultdict(set)
        for key in passages(row, dataset):
            by_title[key[0]].add(key)
        return [sorted(by_title[t]) for t in dict.fromkeys(norm(x[0]) for x in row["supporting_facts"])]
    return [[key] for key in dict.fromkeys((norm(t), norm(body)) for t,body in evidence(row,dataset))]


def label_groups(questions):
    # Transitive components of questions sharing exact support paragraphs.
    parent = list(range(len(questions)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    first = {}
    for i, q in enumerate(questions):
        for group in q["support"]:
            for idx in group:
                root, other = find(i), find(first.setdefault(idx, i))
                parent[max(root,other)] = min(root,other)
    for i, q in enumerate(questions):
        q["group"] = sha("component|" + questions[find(i)]["id"])[:24]
    return Counter(q["group"] for q in questions)


def prepare(dataset, rows, osu, osu_corpus, prior_ids):
    old_ids = {qid(x) for x in osu}
    old_text = {question_key(x) for x in osu}
    prior_ids = set(map(str, prior_ids))
    # Recover prior text when a legacy query is present in this public release.
    prior_text = {question_key(x) for x in rows if qid(x) in prior_ids | old_ids}
    banned = old_ids | prior_ids
    forbidden = old_text | prior_text
    stats = Counter()
    chosen, seen_ids, seen_text = [], set(), set()
    for row in sorted(rows,key=lambda x: sha(SEED + qid(x))):
        uid, text = qid(row), question_key(row)
        if uid in old_ids:
            stats["excluded_osu_id"] += 1
        elif uid in prior_ids:
            stats["excluded_prior_id"] += 1
        elif text in forbidden:
            stats["excluded_old_text"] += 1
        elif uid in seen_ids:
            stats["duplicate_id"] += 1
        elif text in seen_text:
            stats["duplicate_text"] += 1
        else:
            chosen.append(row)
            seen_ids.add(uid)
            seen_text.add(text)
    assert not (seen_ids & banned or seen_text & forbidden)
    eligible = len(chosen)
    if dataset == TW:
        chosen = chosen[:1600]
    if not chosen:
        raise ValueError("No eligible rows")
    # The corpus is fixed before inspecting any annotations. Include all
    # distractors, collapse whitespace and deduplicate only title/body pairs.
    keys, counts = set(), Counter()
    for row in chosen:
        local = list(passages(row,dataset))
        counts[len(local)] += 1
        keys.update(local)
    ids = {key:i for i,key in enumerate(sorted(keys))}
    docs = [title+"\n"+text for title,text in ids]
    assert docs and len(docs) == len(set(docs))
    old_sets = {frozenset((norm(t), norm(b)) for t,b in evidence(r,dataset) if b is not None)
                for r in osu}
    old_supports = set().union(*old_sets)
    old_docs = {(norm(d["title"]),norm(d["text"])) for d in osu_corpus}
    questions, hops = [], Counter()
    for row in chosen:
        gold = groups(row,dataset)
        answers = row["answer"]
        aliases = row.get("answer_aliases") or []
        answers = (answers if isinstance(answers,list) else [answers]) + (
                   aliases if isinstance(aliases,list) else [aliases])
        answers = list(dict.fromkeys(str(a) for a in answers if a is not None and str(a).strip()))
        if not gold or not answers:
            raise ValueError("Missing labels")
        support = [[ids[x] for x in group] for group in gold]
        # A missing group stays in the denominator of all metrics.
        n = len(row.get("question_decomposition") or support)
        hops[n] += 1
        exact = all(len(g)==1 for g in gold)
        signature = frozenset(x for group in gold for x in group)
        new = dict(id=qid(row), question=row["question"], answers=answers, support=support, hops=n,
                   old_support_set=int(exact and signature in old_sets),
                   old_support_count=sum(any(v in old_supports for v in group) for group in gold),
                   old_corpus_count=sum(any(v in old_docs for v in group) for group in gold),
                   support_key=sha(json.dumps(sorted(signature),ensure_ascii=False))[:24])
        questions.append(new)
        stats["support_groups"] += len(support)
        stats["missing_groups"] += sum(not g for g in support)
        stats["redundant_groups"] += sum(len(g)>1 for g in support)
        stats["fully_covered"] += int(all(support))
        stats["old_support_set"] += new["old_support_set"]
        stats["some_old_support"] += int(new["old_support_count"]>0)
        stats["some_old_corpus"] += int(new["old_corpus_count"]>0)
    sizes = label_groups(questions)
    repo, rev, filename, digest = SOURCES[dataset]
    report = dict(dataset=dataset, source_repo=repo, source_revision=rev, source_file=filename,
                  source_sha256=digest, osu_revision=REV, seed=SEED, corpus=len(docs),
                  unique_docs=len(docs), documents_seen_in_osu=len(keys & old_docs),
                  raw_questions=len(rows), eligible_before_cap=eligible, prior_pool=len(prior_ids),
                  osu_pool=len(old_ids), osu_text_overlap=sum(question_key(r) in old_text for r in rows),
                  queries=len(questions), hops=dict(hops), pool_sizes=dict(counts),
                  support_components=len(sizes), largest_component=max(sizes.values()), **stats)
    return dict(docs=docs,questions=questions), report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(SOURCES), required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    d = args.dataset
    obj, report = prepare(d,download(d),fetch(d),fetch(d+"_corpus"),prior(d))
    args.out.mkdir(parents=True,exist_ok=True)
    raw = json.dumps(obj,ensure_ascii=False,separators=(",",":")).encode()
    (args.out/"input.json").write_bytes(raw)
    report["input_sha256"] = hashlib.sha256(raw).hexdigest()
    (args.out/"data_summary.json").write_text(json.dumps(report,indent=2)+"\n", encoding="utf-8")
    print("DATA_SUMMARY",json.dumps(report,sort_keys=True),flush=True)

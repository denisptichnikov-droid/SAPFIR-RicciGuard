"""Pinned HippoRAG 2 evaluation data. Run from the SAPFIR repository root."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time
import unicodedata
import urllib.request

REV = "d5c8329422e0a0b834a15874545cb6a74b4f9b26"
LEGACY = "b144c46df14cabe5f5822d8caded4bec5f709461"
BASE = "https://raw.githubusercontent.com/OSU-NLP-Group/HippoRAG/"
BLOBS = {
    "hotpotqa": "885594857a412c98260802cb81df550a0b63db85",
    "hotpotqa_corpus": "174adf8e813adfed3114283d65cb78091f1dcdc0",
    "2wikimultihopqa": "c87b01db53166b2b85b82d8773c6ed685bab2c16",
    "2wikimultihopqa_corpus": "d2e236375a97ee41d27287b9efb3ef9036d1e072",
    "musique": "fc0fcba05225d0975f0437deb3814418bf570942",
    "musique_corpus": "01ebb7c8a513e64350768acb5679d8c4ebfde241",
}


def fetch(name):
    # The legacy HotpotQA release is paired with the public OpenIE artifacts.
    prefix = LEGACY + "/data/" if name.startswith("hotpotqa") else REV + "/reproduce/dataset/"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(BASE + prefix + name + ".json", timeout=100) as response:
                body = response.read()
            sha = hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest()
            if sha != BLOBS[name]:
                raise ValueError(f"{name} differs from pinned Git blob {BLOBS[name]}")
            print(name, "blob", sha, "sha256", hashlib.sha256(body).hexdigest(), flush=True)
            return json.loads(body)
        except (OSError, ValueError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def prior(dataset, root=Path("data")):
    def rows(name):
        return [json.loads(s) for s in (root/name).read_text(encoding="utf-8-sig").splitlines() if s]
    if dataset == "hotpotqa":
        ids = {x["id"] for name in ("features","exclusions") for x in rows(f"hotpot/{name}.jsonl")}
        assert len(ids) == 200
        # Some branches contain this 83-ID subset of the original 106 questions.
        ms = root/"ms_hotpot/ids.txt"
        if ms.exists():
            assert set(ms.read_text().splitlines()) <= ids
        return ids
    if dataset == "2wikimultihopqa":
        return {x[1] for name in ("twowiki","heldwiki") for x in rows(f"{name}/evidence.jsonl")}
    return set()


def norm(s):
    # Keep case and punctuation. Never infer relevance from a matching title alone.
    return " ".join(unicodedata.normalize("NFC", s).split())


def evidence(row, dataset):
    if "supporting_facts" in row:
        sep = "" if dataset == "hotpotqa" else " "
        by_title = {t: (sep.join(p) if isinstance(p,list) else p) for t,p in row["context"]}
        for t in dict.fromkeys(term[0] for term in row["supporting_facts"]):
            yield (t, by_title.get(t))
    else:
        for p in row.get("paragraphs",row.get("contexts",[])):
            if p.get("is_supporting",True):
                yield p["title"], p.get("paragraph_text", p.get("text"))


def prepare(dataset, corpus, samples, old):
    if isinstance(corpus, dict):
        assert dataset == "hotpotqa"
        corpus = [dict(title=t, text="".join(s)) for t,s in corpus.items()]
    docs = [x["title"]+"\n"+x["text"] for x in corpus]
    equiv = defaultdict(list)
    for idx,x in enumerate(corpus):
        equiv[(norm(x["title"]),norm(x["text"]))].append(idx)
    questions, seen, stats, hops = [], set(), Counter(), Counter()
    for row in samples:
        qid = str(row.get("_id",row.get("id","")))
        if not qid or qid == "None":
            raise ValueError("Missing query ID")
        if qid in old:
            stats["excluded_prior"] += 1
            continue
        if qid in seen:
            stats["duplicate_id"] += 1
            continue
        seen.add(qid)
        answers = row.get("answer",row.get("gold_ans"))
        aliases = row.get("answer_aliases") or []
        if isinstance(aliases,str):
            aliases = [aliases]
        answers = (answers if isinstance(answers,list) else [answers]) + aliases
        answers = list(dict.fromkeys(str(a) for a in answers if a is not None and str(a).strip()))
        if not answers or not row["question"].strip():
            raise ValueError("Missing answer or question")
        gold = list(dict.fromkeys((norm(t),norm(p) if p is not None else None)
                                  for t,p in evidence(row,dataset)))
        if not gold:
            raise ValueError("No reference evidence")
        support = [equiv.get(key,[]) for key in gold]
        # A missing group remains in the denominator, even if the source corpus
        # omits it. The parent scorer should use any(id in retrieved for id in group).
        stats["support_groups"] += len(support)
        stats["missing_groups"] += sum(not g for g in support)
        stats["fully_covered"] += int(all(support))
        stats["redundant_groups"] += sum(len(g)>1 for g in support)
        n = len(row.get("question_decomposition") or support)
        hops[n] += 1
        questions.append(dict(id=qid, question=row["question"], answers=answers, support=support, hops=n))
    questions.sort(key=lambda q: hashlib.sha256(("rag-v1|"+dataset+"|"+q["id"]).encode()).hexdigest())
    assert questions and docs and not seen.intersection(old)
    report = dict(dataset=dataset, source_revision=LEGACY if dataset=="hotpotqa" else REV,
                  corpus=len(docs), unique_docs=len(set(docs)),
                  raw_questions=len(samples), prior_pool=len(old), queries=len(questions),
                  excluded_prior=stats.pop("excluded_prior",0), hops=dict(hops), **stats)
    return {"docs":docs,"questions":questions}, report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["hotpotqa","2wikimultihopqa","musique"],required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    d = a.dataset
    data,report = prepare(d,fetch(d+"_corpus"),fetch(d),prior(d))
    a.out.mkdir(parents=True,exist_ok=True)
    raw = json.dumps(data,ensure_ascii=False,separators=(",",":")).encode()
    (a.out/"input.json").write_bytes(raw)
    report["input_sha256"] = hashlib.sha256(raw).hexdigest()
    (a.out/"data_summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("DATA_SUMMARY",json.dumps(report,sort_keys=True),flush=True)


if __name__ == "__main__":
    main()

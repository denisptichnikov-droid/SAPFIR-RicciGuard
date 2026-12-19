"""CPU adapter for the upstream HippoRAG 2 index, DSPyFilter and PPR.

Use the same Python module name and encoder in both jobs. Only load an
index from this run's own trusted build job (upstream persists igraph pickles).
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import urllib.request


COMMIT = "d5c8329422e0a0b834a15874545cb6a74b4f9b26"
LEGACY = "b144c46df14cabe5f5822d8caded4bec5f709461"
OPENIE_LLM = "gpt-3.5-turbo-1106"
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
SOURCE_BLOBS = {
    "HippoRAG.py": "c836d03332af9b3303a62add859b247005847dc6",
    "rerank.py": "655847936f4eb4da7be61e6cf886b7976acd32af",
    "prompts/filter_default_prompt.py": "68071005949fa4537da58a30f8e3f0c31c906d8a",
}
EXTRACTIONS = {
    "hotpotqa": (9221, "da0bfeaf410dcc70366d664a6207aaa9197fa7ee"),
    "2wikimultihopqa": (6119, "67fd9328ae4bf9ce21647f8e47d28a229c6af20f"),
    "musique": (11656, "0dfcde965e4a153694e89cae352e6b586f247cac"),
}


def _blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def _fetch(dataset):
    n, expected = EXTRACTIONS[dataset]
    name = f"openie_{dataset}_results_ner_{OPENIE_LLM}_{n}.json"
    url = f"https://raw.githubusercontent.com/OSU-NLP-Group/HippoRAG/{LEGACY}/output/{name}"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                raw = response.read()
            if _blob(raw) != expected:
                raise ValueError(f"OpenIE Git blob mismatch for {name}")
            docs = json.loads(raw)["docs"]
            if len(docs) != n:
                raise ValueError(f"Expected {n} OpenIE rows, got {len(docs)}")
            return docs
        except (OSError, ValueError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def _records(docs, passages):
    # Join by complete title + content, independent of order. Never use
    # question text, evidence labels, or a loose title-only match.
    # The legacy Hotpot exporter inserted spaces at sentence boundaries.
    # Require an injective, onto join on every non-whitespace character.
    by_text = {r["passage"]: r for r in docs}
    missing = set(passages).difference(by_text)
    if missing and len(docs) == 9221:
        key = lambda t: "".join(t.split())
        lookup = {key(r["passage"]): r for r in docs}
        keys = set(key(p) for p in passages)
        print("Exact before whitespace normalization", len(passages)-len(missing),
              "unmatched after", len(keys-set(lookup)), "unique", len(keys), len(lookup))
        if len(lookup) == len(keys) == len(docs) and keys == set(lookup):
            by_text = {p: lookup[key(p)] for p in passages}
            missing = set()
    if missing or len(by_text) != len(docs):
        raise ValueError(f"{len(missing)} unmatched passages, "
                         f"{len(docs)-len(by_text)} duplicate OpenIE rows")
    output = {}
    for p in passages:
        r = by_text[p]
        entities = r.get("extracted_entities")
        triples = r.get("extracted_triples")
        output[p] = {
            "passage": p,
            "extracted_entities": ([s for s in entities if isinstance(s, str)]
                                   if isinstance(entities, list) else []),
            "extracted_triples": ([t for t in triples if isinstance(t, list) and len(t) == 3]
                                  if isinstance(triples, list) else []),
        }
    if not any(r["extracted_triples"] for r in output.values()):
        raise ValueError("No OpenIE triples in the selected passages")
    return output


class _Encoder:
    query_instruction_mode = "ignored"

    def __init__(self, encoder):
        self.encoder = encoder

    def batch_encode(self, texts, **kwargs):
        return self.encoder.encode(texts, batch_size=96, normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=False)


class _Recognizer:
    def __init__(self, generator):
        self.generator = generator
        self.calls = 0
        self.seconds = 0.0
        self.error = None
        self.no_header = 0
        self.limit_hits = 0

    def infer(self, messages, max_new_tokens=512, **kwargs):
        start = time.perf_counter()
        try:
            before = self.generator.output_tokens
            limit = min(max_new_tokens, 128)
            answer = self.generator.complete(messages, max_tokens=limit)
            self.limit_hits += int(self.generator.output_tokens - before >= limit)
            self.no_header += int("[[ ## fact_after_filter ## ]]" not in answer)
        except Exception as exc:
            self.error = exc  # DSPyFilter normally catches inference failures.
            raise
        self.seconds += time.perf_counter() - start
        self.calls += 1
        return answer, {}, False


def _engine(source_dir, index_dir, dataset, encoder, recognizer):
    root = Path(source_dir).resolve() / "src"
    for filename, sha in SOURCE_BLOBS.items():
        raw = (root / "hipporag" / filename).read_bytes()
        if _blob(raw) != sha:
            raise ValueError(f"Wrong HippoRAG source {filename}, need {COMMIT}")
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import hipporag
    from hipporag.utils.config_utils import BaseConfig
    if Path(hipporag.__file__).resolve().parent != root / "hipporag":
        raise RuntimeError("Unexpected HippoRAG import")
    # Upstream accepts at most 100 synonyms plus self. Keeping 102
    # candidates also accommodates an empty phrase, bounding CPU RAM.
    config = BaseConfig(dataset=dataset, save_dir=str(index_dir), save_openie=False,
                        synonymy_edge_topk=102, embedding_batch_size=96)
    return hipporag.HippoRAG(
        global_config=config, llm_model_name=OPENIE_LLM,
        embedding_model_name=ENCODER, embedding_model=_Encoder(encoder),
        extraction_llm=recognizer,
        index_identity=f"{COMMIT}/{LEGACY}/{EXTRACTIONS[dataset][1]}/{ENCODER}",
    )


def _summary(rag, passages):
    if set(rag.chunk_embedding_store.text_to_hash_id) != set(passages):
        raise ValueError("HippoRAG index and retrieval corpus do not match")
    return dict(graph_nodes=rag.graph.vcount(), graph_edges=rag.graph.ecount(),
                facts=len(rag.fact_embedding_store.get_all_ids()),
                entities=len(rag.entity_embedding_store.get_all_ids()))


def build(passages, encoder, source_dir, *, dataset, index_dir, stats=None, **kwargs):
    """Build the official index once. Transfer the entire index_dir to shards."""
    start = time.perf_counter()
    records = _records(_fetch(dataset), passages)
    print("HippoRAG OpenIE content matches", len(records), flush=True)
    with _engine(source_dir, index_dir, dataset, encoder, _Recognizer(None)) as rag:
        from hipporag.utils.misc_utils import reformat_openie_results

        def published_batch(rows):
            return reformat_openie_results([
                dict(records[row["content"]], idx=idx) for idx, row in rows.items()
            ])

        rag.openie.batch_openie = published_batch
        rag.index(docs=passages)
        report = _summary(rag, passages)
        if not report["facts"] or not report["graph_edges"]:
            raise ValueError("Empty HippoRAG graph or fact index")
        report.update(source_revision=COMMIT, openie_revision=LEGACY, openie_llm=OPENIE_LLM,
                      openie_git_blob=EXTRACTIONS[dataset][1], matched_docs=len(records),
                      docs_without_triples=sum(not r["extracted_triples"] for r in records.values()),
                      build_seconds=time.perf_counter()-start)
    if stats is not None:
        stats.update(report)
    return report


def retrieve(passages, questions, encoder, top_k, source_dir, *, dataset, generator,
             index_dir=None, stats=None, **kwargs):
    """Return original integer passage IDs. Record recognition costs separately."""
    if index_dir is None:
        with tempfile.TemporaryDirectory() as tmp:
            build(passages, encoder, source_dir, dataset=dataset, index_dir=tmp, stats=stats)
            return retrieve(passages, questions, encoder, top_k, source_dir, dataset=dataset,
                            generator=generator, index_dir=tmp, stats=stats)
    ids = {p: i for i, p in enumerate(passages)}
    if len(ids) != len(passages):
        raise ValueError("Expected distinct passages for unambiguous HippoRAG IDs")
    recognizer = _Recognizer(generator)
    before_in, before_out = generator.input_tokens, generator.output_tokens
    with _engine(source_dir, index_dir, dataset, encoder, recognizer) as rag:
        report = _summary(rag, passages)
        results = rag.retrieve(queries=questions, num_to_retrieve=top_k)
        if recognizer.error is not None:
            raise RuntimeError("Recognition inference failed") from recognizer.error
        if recognizer.calls != len(questions) or len(results) != len(questions):
            raise RuntimeError("Incomplete HippoRAG recognition or retrieval")
        fallback = sum(not r.graph_seeds for r in results)
        report.update(recognition_calls=recognizer.calls, recognition_seconds=recognizer.seconds,
                      recognition_input_tokens=generator.input_tokens-before_in,
                      recognition_missing_header=recognizer.no_header,
                      recognition_limit_hits=recognizer.limit_hits,
                      recognition_output_tokens=generator.output_tokens-before_out,
                      dense_fallback_count=fallback, dense_fallback_rate=fallback/max(1, len(results)),
                      ppr_seconds=rag.ppr_time)
        if stats is not None:
            stats.update(report)
        return [[ids[p] for p in r.docs] for r in results]

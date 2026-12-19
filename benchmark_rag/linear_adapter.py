"""LinearRAG retrieval only, via upstream index() and retrieve() on CPU.

Source: DEEP-PolyU/LinearRAG, ICLR 2026. No source patches, evaluation
labels or OpenAI calls. Install the upstream dependencies and pass a local
checkout at the commit below. Use PYTHONHASHSEED=0 for upstream set order.

The shared encoder and en_core_web_sm replace MPNet and en_core_web_trf.
Pass a single independently shuffled corpus order, since the official graph
adds edges between consecutive numeric passage prefixes. The prefixes are
only supplied to LinearRAG, never to the separate answer generator.
"""
from contextlib import contextmanager
import hashlib
import importlib
from pathlib import Path
import sys
import tempfile
import time


COMMIT = "bcc94e66c221f798801255efba09311d6fbcd8d6"
_BLOBS = {
    "LinearRAG.py": "53aca014c86174e3011271f26e5e6264046b17ab",
    "config.py": "83ab8e6f3ab705d10c6c4cb8c7115672173049ad",
    "ner.py": "e758fde9c9fb152cd967d2beadee36f6ca22462d",
    "embedding_store.py": "2aff57efa77ee4028f5186249014b0ad17ef72d1",
    "utils.py": "50ecc34306949225e728d4b051a03b19bbfcf08e",
}


@contextmanager
def _upstream(source_dir):
    root = Path(source_dir).resolve()
    for fn, expected in _BLOBS.items():
        raw = (root / "src" / fn).read_bytes().replace(b"\r\n", b"\n")
        git_id = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if git_id != expected:
            raise RuntimeError(f"Wrong LinearRAG source {fn}. Required commit {COMMIT}")

    # Upstream uses top-level src imports. Isolate that namespace from
    # another method's src module if both run in the same interpreter.
    def own(name):
        return name == "src" or name.startswith("src.")

    saved = {k: v for k, v in sys.modules.copy().items() if own(k)}
    for name in saved:
        del sys.modules[name]
    sys.path.insert(0, str(root))
    try:
        config = importlib.import_module("src.config")
        impl = importlib.import_module("src.LinearRAG")
        if Path(impl.__file__).resolve() != root / "src" / "LinearRAG.py":
            raise RuntimeError("Unexpected src.LinearRAG import")
        yield config.LinearRAGConfig, impl.LinearRAG
    finally:
        sys.path.remove(str(root))
        for name in list(sys.modules):
            if own(name):
                del sys.modules[name]
        sys.modules.update(saved)


def retrieve(passages, questions, encoder, top_k, source_dir, *,
             spacy_model="en_core_web_sm", batch_size=64, stats=None):
    """Return ranked zero-based corpus indices for every input question.

    passages and questions are lists of strings. encoder is an initialized
    CPU SentenceTransformer. Pass an optional empty stats dictionary to
    collect timings and graph counts. No caches cross dataset boundaries.
    """
    if not passages or top_k <= 0 or batch_size < 1:
        raise ValueError("Nonempty corpus and positive k and batch size required")
    if not all(isinstance(s, str) for s in passages):
        raise TypeError("Passages must be strings")
    if not all(isinstance(s, str) for s in questions):
        raise TypeError("Questions must be strings")
    k = min(top_k, len(passages))
    indexed = [f"{i}:{p}" for i, p in enumerate(passages)]
    lookup = {p: i for i, p in enumerate(indexed)}
    # Upstream retrieve() returns the supplied answer as metadata. Do not
    # expose reference answers to either the indexer or the retriever.
    inputs = [{"question": q, "answer": ""} for q in questions]
    with _upstream(source_dir) as (Config, LinearRAG), tempfile.TemporaryDirectory(
            prefix="linear-index-") as workdir:
        class Instrumented(LinearRAG):
            dense_fallbacks = 0

            def get_seed_entities(self, question):
                if not self.entity_hash_ids:
                    # The stock empty-query branch handles an entity-free
                    # corpus just like a question without named entities.
                    seeds = ([], [], [], [])
                else:
                    seeds = super().get_seed_entities(question)
                self.dense_fallbacks += int(not seeds[1])
                return seeds

        # Match the CLI defaults of upstream run.py (which override some
        # dataclass defaults). NER uses floor(n/max_workers) as batch size.
        config = Config(
            dataset_name="shared", working_dir=workdir, embedding_model=encoder,
            spacy_model=spacy_model, llm_model=None,
            max_workers=min(16, len(passages)), batch_size=batch_size,
            max_iterations=3, iteration_threshold=0.4, passage_ratio=2,
            top_k_sentence=3, retrieval_top_k=k, use_vectorized_retrieval=False,
        )
        t0 = time.perf_counter()
        engine = Instrumented(config)
        engine.index(indexed)
        t1 = time.perf_counter()
        print(f"LinearRAG indexed {len(indexed)} passages, "
              f"{engine.graph.vcount()} vertices, {engine.graph.ecount()} edges, "
              f"{t1-t0:.1f} seconds", flush=True)
        results = engine.retrieve(inputs)
        t2 = time.perf_counter()
        if len(results) != len(inputs):
            raise RuntimeError("Missing query results in LinearRAG")
        rankings = []
        for q, result in zip(questions, results):
            ids = [lookup[p] for p in result["sorted_passage"]]
            if result["question"] != q or len(ids) != k or len(set(ids)) != k:
                raise RuntimeError("LinearRAG result order or candidate count mismatch")
            rankings.append(ids)
        if stats is not None:
            stats.update(
                commit=COMMIT, ner=spacy_model,
                vertices=engine.graph.vcount(), edges=engine.graph.ecount(),
                sentences=len(engine.sentence_hash_ids),
                entities=len(engine.entity_hash_ids),
                index_seconds=t1-t0, query_seconds=t2-t1,
                dense_fallbacks=engine.dense_fallbacks,
            )
        return rankings

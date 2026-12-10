"""
Step 2b: hybrid retrieval (BM25 + dense embeddings, fused with Reciprocal Rank Fusion).

Pipeline:  TransactionAlert -> query text -> [BM25 ranking] + [dense ranking] -> RRF -> top-k chunks
Every result is a `RetrievedChunk`, so it carries the file name, chunk id and
section/page needed for citations.

Step 3 adds an optional cross-encoder re-ranker: the hybrid retriever returns a wider candidate pool
(default 30 chunks) and the cross-encoder re-scores each (query, chunk) pair jointly, which is slower
but much better at telling a lookalike document from the right one.

Why two retrievers?
  * BM25 is exact-match: account numbers, invoice ids, company names, amounts.
  * Dense embeddings capture meaning: "consulting fees" vs. "pet grooming business".
  RRF merges the two rank lists without having to calibrate their score scales.

CLI:
    # free-text query
    python -m src.retrieve search --query "Vendor ABC quarterly fee cap" --top-k 5
    # use a transaction file as the query
    python -m src.retrieve search --txn data/transactions/CASE-01_TXN-2026-0001.json
    # keyword-only (no model download needed)
    python -m src.retrieve search --txn data/transactions/CASE-01_TXN-2026-0001.json --mode bm25
    # measure Recall@k on every golden case
    python -m src.retrieve eval --ks 5,8,10
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

from src.ingest import DEFAULT_DOCS_DIR, DEFAULT_MAX_CHARS, DEFAULT_MIN_CHARS, ROOT, build_chunks
from src.schemas import DocumentChunk, GoldenCaseSet, RetrievedChunk, TransactionAlert

if TYPE_CHECKING:  # numpy is imported lazily so that --mode bm25 works without it
    import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANKER = "BAAI/bge-reranker-base"
DEFAULT_POOL = 30  # candidates handed to the re-ranker
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_CACHE_DIR = ROOT / "data" / "index"
DEFAULT_GOLDEN = ROOT / "eval" / "golden_cases.json"
RRF_K = 60  # standard constant from the original RRF paper
DEFAULT_ENTITY_WEIGHT = 0.25  # weight of the per-company queries relative to the main transaction query
DEFAULT_MAX_PER_DOC = 2  # max chunks per file in the final top-k (see HybridRetriever.search)

# An embedder maps (texts, is_query) -> L2-normalised float32 matrix of shape (n, dim).
Embedder = Callable[[list[str], bool], "np.ndarray"]


# --------------------------------------------------------------------------- #
# Tokenisation
# --------------------------------------------------------------------------- #
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")
_SPLIT_RE = re.compile(r"[-_./]")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were will with "
    "per not no any all each shall may must under".split()
)


def normalize_text(text: str) -> str:
    """Lower-case and canonicalise numbers so '148,000.00' and '148000' tokenise identically."""
    text = text.lower()
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # thousands separators
    text = re.sub(r"(?<=\d)\.00\b", "", text)        # trailing .00
    return text


def tokenize(text: str) -> list[str]:
    """
    Word tokeniser that keeps identifiers searchable both whole and in parts:
    'ACCT-EXT-DE-5521' -> ['acct-ext-de-5521', 'acct', 'ext', 'de', '5521'].
    """
    tokens: list[str] = []
    for match in _TOKEN_RE.findall(normalize_text(text)):
        parts = _SPLIT_RE.split(match)
        if len(parts) > 1:
            tokens.append(match)
        tokens.extend(parts)
    return [t for t in tokens if t and t not in _STOPWORDS and (len(t) > 1 or t.isdigit())]


def chunk_index_text(chunk: DocumentChunk) -> str:
    """
    Text that is indexed for a chunk: file name + section path + body.
    Adding the file name and section helps queries such as 'KYC profile of X' find the right file.
    The chunk's own `text` (used for citations) is never modified.
    """
    return " ".join(filter(None, [chunk.doc_id.replace("_", " "), chunk.section, chunk.text]))


# --------------------------------------------------------------------------- #
# BM25 (Okapi) -- small pure-Python implementation, fine for thousands of chunks
# --------------------------------------------------------------------------- #
class BM25Index:
    """Okapi BM25 over a small in-memory corpus. k1 = term-frequency saturation, b = document-length normalisation."""
    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        """Pre-compute document lengths, per-document term counts and the IDF of every term."""
        self.k1, self.b = k1, b
        self.n_docs = len(docs_tokens)
        self.doc_len = [len(d) for d in docs_tokens]
        self.avg_len = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0
        self.term_freqs = [Counter(d) for d in docs_tokens]
        doc_freq: Counter[str] = Counter()
        for tf in self.term_freqs:
            doc_freq.update(tf.keys())
        # "+1" inside the log keeps IDF non-negative for very common terms
        self.idf = {t: math.log(1 + (self.n_docs - n + 0.5) / (n + 0.5)) for t, n in doc_freq.items()}

    def scores(self, query_tokens: list[str]) -> list[float]:
        """BM25 score of every document for the query tokens (0.0 when no query term occurs in a document)."""
        out = [0.0] * self.n_docs
        for term in set(query_tokens):
            idf = self.idf.get(term)
            if idf is None:
                continue  # term never appears in the corpus
            for i, tf in enumerate(self.term_freqs):
                freq = tf.get(term, 0)
                if freq:
                    norm = 1 - self.b + self.b * self.doc_len[i] / self.avg_len
                    out[i] += idf * freq * (self.k1 + 1) / (freq + self.k1 * norm)
        return out


# --------------------------------------------------------------------------- #
# Dense index (cosine similarity over normalised embeddings, cached on disk)
# --------------------------------------------------------------------------- #
def sentence_transformer_embedder(model_name: str = DEFAULT_MODEL) -> Embedder:
    """Build an embedder backed by a local sentence-transformers model (downloaded on first use)."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Dense retrieval needs sentence-transformers: pip install sentence-transformers\n"
            "Or run keyword-only retrieval with: --mode bm25"
        ) from exc

    logger.info("Loading embedding model %s ...", model_name)
    model = SentenceTransformer(model_name)

    def embed(texts: list[str], is_query: bool) -> "np.ndarray":
        """Embed `texts`. bge models expect an instruction prefix on QUERIES only, never on documents."""
        if is_query and "bge" in model_name.lower():
            texts = [BGE_QUERY_PREFIX + t for t in texts]  # bge models expect this prefix for queries only
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
        return vectors.astype("float32")

    return embed


class DenseIndex:
    """Dense index: one L2-normalised vector per chunk, cosine similarity via dot product, cached on disk."""
    def __init__(self, texts: list[str], embedder: Embedder, cache_key: str, cache_dir: Optional[Path]) -> None:
        """Embed the chunks, or load the cached matrix. `cache_key` identifies the model; the corpus text is hashed as well."""
        import numpy as np

        self._np = np
        self._embedder = embedder
        self.matrix = self._load_or_build(texts, cache_key, cache_dir)

    def _load_or_build(self, texts: list[str], cache_key: str, cache_dir: Optional[Path]) -> "np.ndarray":
        """Return the embedding matrix from the cache if this exact corpus and model were embedded before."""
        np = self._np
        cache_file = None
        if cache_dir is not None:
            digest = hashlib.sha256((cache_key + "\x00" + "\x00".join(texts)).encode("utf-8")).hexdigest()[:16]
            cache_file = Path(cache_dir) / f"dense_{digest}.npy"
            if cache_file.exists():
                logger.info("Loaded cached embeddings: %s", cache_file.name)
                return np.load(cache_file)
        logger.info("Embedding %d chunks ...", len(texts))
        matrix = self._embedder(texts, False)
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_file, matrix)
        return matrix

    def similarities(self, query: str) -> "np.ndarray":
        """Cosine similarity between the query and every chunk."""
        q = self._embedder([query], True)[0]
        return self.matrix @ q  # cosine similarity, since both sides are L2-normalised


# --------------------------------------------------------------------------- #
# Hybrid retriever
# --------------------------------------------------------------------------- #
class HybridRetriever:
    """BM25 + dense retrieval merged with Reciprocal Rank Fusion. `mode` can restrict it to a single ranker."""
    def __init__(
        self,
        chunks: list[DocumentChunk],
        mode: str = "hybrid",
        model_name: str = DEFAULT_MODEL,
        embedder: Optional[Embedder] = None,
        cache_dir: Optional[Path] = DEFAULT_CACHE_DIR,
        rrf_k: int = RRF_K,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
    ) -> None:
        """Build the indexes for the requested mode. Indexed text = file name + section + body (see chunk_index_text)."""
        if mode not in {"bm25", "dense", "hybrid"}:
            raise ValueError(f"mode must be bm25 | dense | hybrid, got {mode!r}")
        self.chunks, self.mode = chunks, mode
        self.rrf_k, self.weights = rrf_k, {"bm25": bm25_weight, "dense": dense_weight}

        index_texts = [chunk_index_text(c) for c in chunks]
        self.bm25 = BM25Index([tokenize(t) for t in index_texts]) if mode in {"bm25", "hybrid"} else None
        self.dense = None
        if mode in {"dense", "hybrid"}:
            embedder = embedder or sentence_transformer_embedder(model_name)
            self.dense = DenseIndex(index_texts, embedder, model_name, cache_dir)

    def _fuse(self, query: str, candidates: int):
        """Rank one query with every active ranker and merge with RRF. Returns (fused, bm25_scores, dense_scores)."""
        n = len(self.chunks)
        bm25_scores = self.bm25.scores(tokenize(query)) if self.bm25 else None
        dense_scores = [float(s) for s in self.dense.similarities(query)] if self.dense else None
        fused: dict[int, float] = {}
        for name, scores in (("bm25", bm25_scores), ("dense", dense_scores)):
            if scores is None:
                continue
            order = sorted(range(n), key=lambda i: (-scores[i], i))[:candidates]
            for rank, i in enumerate(order, start=1):
                if name == "bm25" and scores[i] <= 0:
                    break  # no keyword overlap at all -> not a BM25 candidate
                fused[i] = fused.get(i, 0.0) + self.weights[name] / (self.rrf_k + rank)
        return fused, bm25_scores, dense_scores

    def _finalize(self, fused, bm25_scores, dense_scores, top_k, max_per_doc) -> list[RetrievedChunk]:
        """Sort by fused score, apply the per-file cap, keep `top_k`, and wrap the results as RetrievedChunk objects."""
        ranked: list[int] = []
        per_doc: Counter[str] = Counter()
        for i in sorted(fused, key=lambda i: (-fused[i], i)):
            doc_id = self.chunks[i].doc_id
            if max_per_doc is not None and per_doc[doc_id] >= max_per_doc:
                continue
            per_doc[doc_id] += 1
            ranked.append(i)
            if len(ranked) == top_k:
                break
        return [
            RetrievedChunk(
                chunk=self.chunks[i],
                bm25_score=bm25_scores[i] if bm25_scores else None,
                dense_score=dense_scores[i] if dense_scores else None,
                fused_score=fused[i],
            )
            for i in ranked
        ]

    def search(
        self, query: str, top_k: int = 8, candidates: int = 30, max_per_doc: Optional[int] = DEFAULT_MAX_PER_DOC
    ) -> list[RetrievedChunk]:
        """
        Return the `top_k` best chunks for one query.
        `candidates`  : how deep each ranker contributes to the fusion.
        `max_per_doc` : at most this many chunks from any single file (None = no cap). Chunks are short, so
                        without a cap one file with many matching chunks can crowd out other relevant files.
        """
        fused, bm25_scores, dense_scores = self._fuse(query, candidates)
        return self._finalize(fused, bm25_scores, dense_scores, top_k, max_per_doc)

    def search_multi(
        self,
        queries: list[tuple[str, float]],
        top_k: int = 8,
        candidates: int = 30,
        max_per_doc: Optional[int] = DEFAULT_MAX_PER_DOC,
    ) -> list[RetrievedChunk]:
        """
        Run several (query, weight) pairs and add their fused scores (RRF over RRF).
        The first query is treated as the main one: its raw BM25 / dense scores are the ones reported.
        """
        total: dict[int, float] = {}
        main_bm25 = main_dense = None
        for j, (query, weight) in enumerate(queries):
            fused, bm25_scores, dense_scores = self._fuse(query, candidates)
            if j == 0:
                main_bm25, main_dense = bm25_scores, dense_scores
            for i, value in fused.items():
                total[i] = total.get(i, 0.0) + weight * value
        return self._finalize(total, main_bm25, main_dense, top_k, max_per_doc)

# --------------------------------------------------------------------------- #
# Query construction
# --------------------------------------------------------------------------- #
def build_query(alert: TransactionAlert) -> str:
    """
    Turn a transaction alert into a retrieval query. We include names, account ids,
    customer ids, amount and narrative because those strings are exactly what KYC files,
    contracts and invoices mention. Country codes and the alert-rule name are left out
    (they do not appear in documents and would only add noise).
    """
    parts = [
        f"Payment of {alert.amount:f} {alert.currency} via {alert.channel} on {alert.timestamp.date()}",
        f"from {alert.originator.name} account {alert.originator.account_id}",
        f"customer {alert.originator.customer_id}" if alert.originator.customer_id else "",
        f"to {alert.beneficiary.name} account {alert.beneficiary.account_id}",
        f"customer {alert.beneficiary.customer_id}" if alert.beneficiary.customer_id else "",
        f"narrative: {alert.narrative}" if alert.narrative else "",
        f"related transactions {' '.join(alert.related_transaction_ids)}" if alert.related_transaction_ids else "",
    ]
    return " ".join(p for p in parts if p)


# Document-type hints: a transaction query is full of account numbers and amounts, which registry extracts and
# ownership documents do not contain. These per-company queries ask for those documents by company name instead.
ENTITY_HINTS = ("company registration extract", "corporate structure shareholders beneficial owners directors")


def build_queries(alert: TransactionAlert, entity_weight: float = DEFAULT_ENTITY_WEIGHT) -> list[tuple[str, float]]:
    """Main transaction query (weight 1.0) + one query per company and document-type hint (weight `entity_weight`)."""
    queries = [(build_query(alert), 1.0)]
    if entity_weight > 0:
        for party in (alert.originator, alert.beneficiary):
            if party.entity_type == "individual":
                continue  # individuals have no registry or ownership documents
            queries += [(f"{hint} {party.name}", entity_weight) for hint in ENTITY_HINTS]
    return queries


def run_alert_query(retriever: "HybridRetriever", alert: TransactionAlert, top_k: int, candidates: int,
                    max_per_doc: Optional[int], entity_weight: float) -> list[RetrievedChunk]:
    """Hybrid retrieval for one alert: the single main query, or the multi-query variant when entity_weight > 0."""
    queries = build_queries(alert, entity_weight)
    if len(queries) == 1:
        return retriever.search(queries[0][0], top_k=top_k, candidates=candidates, max_per_doc=max_per_doc)
    return retriever.search_multi(queries, top_k=top_k, candidates=candidates, max_per_doc=max_per_doc)

# --------------------------------------------------------------------------- #
# Cross-encoder re-ranking (Step 3)
# --------------------------------------------------------------------------- #
# A score function maps [(query, passage), ...] -> [relevance score, ...]. Injectable so tests need no model.
ScoreFn = Callable[[list[tuple[str, str]]], list[float]]


def cross_encoder_score_fn(model_name: str = DEFAULT_RERANKER) -> ScoreFn:
    """Build a score function backed by a local sentence-transformers CrossEncoder (downloaded on first use)."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError(
            "Re-ranking needs sentence-transformers: pip install sentence-transformers\n"
            "Or skip re-ranking with: --no-rerank"
        ) from exc

    logger.info("Loading cross-encoder %s ...", model_name)
    model = CrossEncoder(model_name)

    def score(pairs: list[tuple[str, str]]) -> list[float]:
        """Score (query, passage) pairs with the cross-encoder; a higher score means more relevant."""
        return [float(x) for x in model.predict(pairs, show_progress_bar=False)]

    return score


class CrossEncoderReranker:
    """
    Re-scores retrieved chunks with a cross-encoder.

    The retrieval stage uses several queries per alert (the transaction itself plus one per company), so each
    chunk is scored against ALL of them and keeps its BEST score. This keeps registry/ownership documents
    alive: they answer the per-company queries even though they say nothing about the payment itself.
    """

    def __init__(self, model_name: str = DEFAULT_RERANKER, score_fn: Optional[ScoreFn] = None) -> None:
        """`score_fn` is injectable so tests (and other models) need no model download."""
        self._score = score_fn or cross_encoder_score_fn(model_name)

    def rerank(
        self,
        queries: list[str],
        results: list[RetrievedChunk],
        top_k: int,
        max_per_doc: Optional[int] = DEFAULT_MAX_PER_DOC,
    ) -> list[RetrievedChunk]:
        """Re-order `results` by cross-encoder relevance and keep the best `top_k` (multi-query rule: see class docstring)."""
        if not results:
            return []
        n = len(results)
        passages = [chunk_index_text(r.chunk) for r in results]
        scores = self._score([(q, passage) for q in queries for passage in passages])
        best = [max(scores[j * n + i] for j in range(len(queries))) for i in range(n)]

        order = sorted(range(n), key=lambda i: (-best[i], i))  # ties keep the retrieval order
        kept: list[RetrievedChunk] = []
        per_doc: Counter[str] = Counter()
        for i in order:
            doc_id = results[i].chunk.doc_id
            if max_per_doc is not None and per_doc[doc_id] >= max_per_doc:
                continue
            per_doc[doc_id] += 1
            r = results[i]
            kept.append(RetrievedChunk(chunk=r.chunk, bm25_score=r.bm25_score, dense_score=r.dense_score,
                                       fused_score=r.fused_score, rerank_score=best[i]))
            if len(kept) == top_k:
                break
        return kept


def retrieve_for_alert(
    retriever: "HybridRetriever",
    alert: TransactionAlert,
    *,
    top_k: int = 8,
    candidates: int = 30,
    max_per_doc: Optional[int] = DEFAULT_MAX_PER_DOC,
    entity_weight: float = DEFAULT_ENTITY_WEIGHT,
    reranker: Optional[CrossEncoderReranker] = None,
    pool: int = DEFAULT_POOL,
) -> list[RetrievedChunk]:
    """Full retrieval for one alert: hybrid search (+ per-company queries) and, if given, cross-encoder re-ranking."""
    if reranker is None:
        return run_alert_query(retriever, alert, top_k, candidates, max_per_doc, entity_weight)
    # Wider pool and a looser per-file cap here; the re-ranker applies the final cap.
    wide = run_alert_query(retriever, alert, max(pool, top_k), candidates, None, entity_weight)
    queries = [q for q, _ in build_queries(alert, entity_weight)]
    return reranker.rerank(queries, wide, top_k, max_per_doc)

# --------------------------------------------------------------------------- #
# Evaluation on golden cases (retrieval only; no LLM involved)
# --------------------------------------------------------------------------- #
def evaluate_retrieval(
    retriever: HybridRetriever,
    golden: GoldenCaseSet,
    ks: list[int],
    candidates: int = 30,
    max_per_doc: Optional[int] = DEFAULT_MAX_PER_DOC,
    entity_weight: float = DEFAULT_ENTITY_WEIGHT,
    reranker: Optional[CrossEncoderReranker] = None,
    pool: int = DEFAULT_POOL,
) -> dict:
    """
    For every golden case: query with its transaction, take the top-k chunks, and check at FILE level
      * recall   = |expected files found in top-k| / |expected files|
      * distractors = forbidden files that appear in top-k (informational at this stage;
        the re-ranker/generator in Step 3 is expected to filter them out)
    """
    max_k = max(ks)
    file_chars: Counter[str] = Counter()
    for c in retriever.chunks:
        file_chars[c.file_name] += len(c.text)
    per_case = []
    for case in golden.cases:
        results = retrieve_for_alert(
            retriever, case.transaction, top_k=max_k, candidates=candidates, max_per_doc=max_per_doc,
            entity_weight=entity_weight, reranker=reranker, pool=pool,
        )
        ranked_files = [r.chunk.file_name for r in results]
        expected, forbidden = set(case.expected_reference_files), set(case.forbidden_files)
        row = {"case_id": case.case_id, "category": case.category.value, "by_k": {}}
        for k in ks:
            found = set(ranked_files[:k])
            got: Counter[str] = Counter()
            for r in results[:k]:
                got[r.chunk.file_name] += len(r.chunk.text)
            row["by_k"][k] = {
                "recall": len(expected & found) / len(expected) if expected else 1.0,
                # share of the expected files' TEXT that reaches the context (what the generator can actually read)
                "coverage": sum(got[f] / file_chars[f] for f in expected if file_chars[f]) / len(expected) if expected else 1.0,
                "missing": sorted(expected - found),
                "distractors": sorted(forbidden & found),
            }
        row["top_files"] = list(dict.fromkeys(ranked_files))  # de-duplicated, rank order
        per_case.append(row)

    summary = {}
    for k in ks:
        recalls = [r["by_k"][k]["recall"] for r in per_case]
        summary[k] = {
            "mean_recall": sum(recalls) / len(recalls),
            "mean_coverage": sum(r["by_k"][k]["coverage"] for r in per_case) / len(per_case),
            "full_recall_cases": sum(1 for x in recalls if x == 1.0),
            "cases_with_distractor": sum(1 for r in per_case if r["by_k"][k]["distractors"]),
            "n_cases": len(per_case),
        }
    return {"summary": summary, "cases": per_case}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _make_retriever(args: argparse.Namespace) -> HybridRetriever:
    """Parse the documents and build the retriever described by the CLI arguments."""
    chunks = build_chunks(args.docs_dir, args.max_chars, args.min_chars)
    logger.info("Indexed %d chunks from %d documents", len(chunks), len({c.doc_id for c in chunks}))
    return HybridRetriever(chunks, mode=args.mode, model_name=args.model)


def _make_reranker(args: argparse.Namespace) -> Optional[CrossEncoderReranker]:
    """Create the cross-encoder only when --rerank was given (loading it is slow)."""
    return CrossEncoderReranker(args.reranker_model) if args.rerank else None


def _print_results(results: list[RetrievedChunk], snippet_chars: int) -> None:
    """Human-readable listing of search results with their scores and a short snippet."""
    for rank, r in enumerate(results, start=1):
        c = r.chunk
        where = f"p.{c.page}" if c.page else (c.section or "-")
        scores = " ".join(
            f"{name}={val:.3f}" for name, val in (("bm25", r.bm25_score), ("dense", r.dense_score)) if val is not None
        )
        rerank = f"  rerank={r.rerank_score:.3f}" if r.rerank_score is not None else ""
        print(f"#{rank}  rrf={r.fused_score:.4f}{rerank}  {scores}")
        print(f"    file:    {c.file_name}")
        print(f"    chunk:   {c.chunk_id}   section: {where}   chars: {c.char_start}-{c.char_end}")
        print(f"    snippet: {' '.join(c.text.split())[:snippet_chars]}")


def _cmd_search(args: argparse.Namespace) -> int:
    """`search` sub-command: run one query (free text or a transaction file) and print the results."""
    retriever = _make_retriever(args)
    if args.txn:
        alert = TransactionAlert.model_validate_json(Path(args.txn).read_text(encoding="utf-8"))
        for query, weight in build_queries(alert, args.entity_weight):
            print(f"Query (weight {weight}): {query}")
        print()
        results = retrieve_for_alert(
            retriever, alert, top_k=args.top_k, candidates=args.candidates, max_per_doc=args.max_per_doc or None,
            entity_weight=args.entity_weight, reranker=_make_reranker(args), pool=args.pool,
        )
    else:
        print(f"Query: {args.query}\n")
        results = retriever.search(args.query, top_k=args.top_k, candidates=args.candidates, max_per_doc=args.max_per_doc or None)
    if args.json:
        print(json.dumps([json.loads(r.model_dump_json()) for r in results], indent=2, ensure_ascii=False))
    else:
        _print_results(results, args.snippet_chars)
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    """`eval` sub-command: Recall@k and text coverage on the golden cases, optionally written as a JSON report."""
    ks = sorted({int(x) for x in args.ks.split(",")})
    golden = GoldenCaseSet.model_validate_json(Path(args.golden).read_text(encoding="utf-8"))
    report = evaluate_retrieval(
        _make_retriever(args), golden, ks, args.candidates, args.max_per_doc or None, args.entity_weight,
        reranker=_make_reranker(args), pool=args.pool,
    )

    max_k = ks[-1]
    print(f"\nPer-case results at k={max_k} (mode={args.mode}, rerank={args.rerank})")
    print(f"{'case':<9}{'category':<14}{'recall':<8}{'missing / distractors retrieved'}")
    for row in report["cases"]:
        cell = row["by_k"][max_k]
        notes = []
        if cell["missing"]:
            notes.append("MISSING " + ", ".join(cell["missing"]))
        if cell["distractors"]:
            notes.append("distractor " + ", ".join(cell["distractors"]))
        print(f"{row['case_id']:<9}{row['category']:<14}{cell['recall']:<8.2f}{'; '.join(notes) or '-'}")

    print("\nSummary (top-k chunks, file-level)")
    print(f"{'k':<4}{'mean recall':<13}{'text coverage':<15}{'full-recall cases':<20}{'cases w/ distractor in top-k'}")
    for k in ks:
        s = report["summary"][k]
        print(f"{k:<4}{s['mean_recall']:<13.3f}{s['mean_coverage']:<15.3f}{s['full_recall_cases']}/{s['n_cases']:<17}{s['cases_with_distractor']}/{s['n_cases']}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nWrote {args.out}")
    if args.fail_under is not None and report["summary"][max_k]["mean_recall"] < args.fail_under:
        print(f"FAIL: mean recall@{max_k} below {args.fail_under}")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point with the `search` and `eval` sub-commands."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    common.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS, help="chunk size, see src.ingest")
    common.add_argument("--min-chars", type=int, default=DEFAULT_MIN_CHARS, help="merge chunks shorter than this (0 disables)")
    common.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    common.add_argument("--model", default=DEFAULT_MODEL, help="sentence-transformers model for dense/hybrid")
    common.add_argument("--candidates", type=int, default=30, help="how many results each ranker feeds into fusion")
    common.add_argument(
        "--max-per-doc", type=int, default=DEFAULT_MAX_PER_DOC,
        help="max chunks per file in the final top-k; 0 disables the cap",
    )
    common.add_argument(
        "--entity-weight", type=float, default=DEFAULT_ENTITY_WEIGHT,
        help="weight of the per-company registry/ownership queries (transaction input only); 0 disables them",
    )
    common.add_argument("--rerank", action="store_true", help="re-rank the candidate pool with a cross-encoder")
    common.add_argument("--reranker-model", default=DEFAULT_RERANKER)
    common.add_argument("--pool", type=int, default=DEFAULT_POOL, help="candidates passed to the re-ranker")
    common.add_argument("-v", "--verbose", action="store_true")

    parser = argparse.ArgumentParser(prog="python -m src.retrieve", description="Hybrid retrieval over compliance docs.")
    sub = parser.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("search", parents=[common], help="run one query")
    group = sp.add_mutually_exclusive_group(required=True)
    group.add_argument("--query", help="free-text query")
    group.add_argument("--txn", type=Path, help="path to a TransactionAlert JSON file")
    sp.add_argument("--top-k", type=int, default=5)
    sp.add_argument("--snippet-chars", type=int, default=160)
    sp.add_argument("--json", action="store_true", help="print results as JSON (RetrievedChunk objects)")
    sp.set_defaults(func=_cmd_search)

    ep = sub.add_parser("eval", parents=[common], help="Recall@k on eval/golden_cases.json")
    ep.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    ep.add_argument("--ks", default="5,8,10", help="comma-separated k values")
    ep.add_argument("--out", type=Path, help="write the full report as JSON")
    ep.add_argument("--fail-under", type=float, help="exit 1 if mean recall at the largest k is below this")
    ep.set_defaults(func=_cmd_eval)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    try:
        return args.func(args)
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

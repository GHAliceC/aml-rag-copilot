"""Step 2 tests: chunking invariants, tokenisation, BM25, and hybrid fusion. Run with: pytest -q"""

import hashlib
from pathlib import Path

import numpy as np

from src.ingest import DEFAULT_DOCS_DIR, build_chunks
from src.retrieve import BM25Index, HybridRetriever, build_query, evaluate_retrieval, tokenize
from src.schemas import GoldenCaseSet, TransactionAlert

ROOT = Path(__file__).resolve().parent.parent


def _fake_embedder(texts, is_query):
    """Deterministic hashed bag-of-words embedder: lets us test fusion/caching without downloading a model."""
    out = np.zeros((len(texts), 256), dtype="float32")
    for row, text in enumerate(texts):
        for tok in tokenize(text):
            out[row, int(hashlib.md5(tok.encode()).hexdigest(), 16) % 256] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms == 0, 1, norms)


def test_chunk_text_is_exact_slice_of_source_file():
    for chunk in build_chunks(DEFAULT_DOCS_DIR):
        source = (DEFAULT_DOCS_DIR / chunk.file_name).read_text(encoding="utf-8")
        assert source[chunk.char_start:chunk.char_end] == chunk.text


def test_chunk_ids_are_unique_and_prefixed_by_doc_id():
    chunks = build_chunks(DEFAULT_DOCS_DIR)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(c.chunk_id.startswith(c.doc_id + "#c") for c in chunks)


def test_sections_carry_heading_path():
    chunks = [c for c in build_chunks(DEFAULT_DOCS_DIR) if c.doc_id == "contract_vendor_abc"]
    fees = [c for c in chunks if "EUR 150,000" in c.text]
    assert fees and fees[0].section.startswith("Master Services Agreement")


def test_tiny_sections_are_merged_but_still_cover_the_whole_file():
    merged = [c for c in build_chunks(DEFAULT_DOCS_DIR) if c.doc_id == "contract_vendor_abc"]
    unmerged = [c for c in build_chunks(DEFAULT_DOCS_DIR, min_chars=0) if c.doc_id == "contract_vendor_abc"]
    assert len(merged) < len(unmerged)
    assert all(len(c.text) >= 250 for c in merged[:-1])
    assert any("more sections" in (c.section or "") for c in merged)
    for c in merged:  # the exact-slice invariant must survive merging
        source = (DEFAULT_DOCS_DIR / c.file_name).read_text(encoding="utf-8")
        assert source[c.char_start:c.char_end] == c.text


def test_small_max_chars_splits_but_keeps_invariant():
    big = build_chunks(DEFAULT_DOCS_DIR, max_chars=1200)
    small = build_chunks(DEFAULT_DOCS_DIR, max_chars=150)
    assert len(small) >= len(big)
    for c in small:
        assert (DEFAULT_DOCS_DIR / c.file_name).read_text(encoding="utf-8")[c.char_start:c.char_end] == c.text


def test_tokenizer_keeps_identifiers_and_normalises_numbers():
    toks = tokenize("Wire EUR 148,000.00 to ACCT-EXT-DE-5521")
    assert "148000" in toks and "acct-ext-de-5521" in toks and "5521" in toks


def test_bm25_ranks_exact_identifier_first():
    docs = ["wire to acct-ext-de-5521 vendor", "wire to acct-ext-sc-5547 other", "unrelated text about fish"]
    index = BM25Index([tokenize(d) for d in docs])
    scores = index.scores(tokenize("ACCT-EXT-DE-5521"))
    assert scores.index(max(scores)) == 0 and scores[2] == 0.0


def test_hybrid_returns_scored_chunks_with_both_rankers():
    chunks = build_chunks(DEFAULT_DOCS_DIR)
    retriever = HybridRetriever(chunks, mode="hybrid", embedder=_fake_embedder, cache_dir=None)
    results = retriever.search("Vendor ABC quarterly service fee cap", top_k=3)
    assert len(results) == 3
    assert results[0].chunk.file_name == "contract_vendor_abc.md"
    assert all(r.bm25_score is not None and r.dense_score is not None and r.fused_score > 0 for r in results)


def test_dense_cache_roundtrip(tmp_path):
    chunks = build_chunks(DEFAULT_DOCS_DIR)
    HybridRetriever(chunks, mode="dense", embedder=_fake_embedder, cache_dir=tmp_path)
    assert len(list(tmp_path.glob("dense_*.npy"))) == 1
    calls = []
    HybridRetriever(chunks, mode="dense", embedder=lambda t, q: calls.append(1) or _fake_embedder(t, q), cache_dir=tmp_path)
    assert calls == []  # second build must hit the cache and not re-embed the corpus


def test_bm25_recall_on_all_50_golden_cases_at_k10():
    """File-level recall of the keyword retriever alone. Measured value is 0.993; the floor leaves a little margin."""
    golden = GoldenCaseSet.model_validate_json((ROOT / "eval" / "golden_cases.json").read_text(encoding="utf-8"))
    assert len(golden.cases) == 50
    retriever = HybridRetriever(build_chunks(DEFAULT_DOCS_DIR), mode="bm25")
    report = evaluate_retrieval(retriever, golden, ks=[10])
    assert report["summary"][10]["mean_recall"] >= 0.98


def test_build_query_contains_ids_and_amount():
    alert = TransactionAlert.model_validate_json(next((ROOT / "data" / "transactions").glob("CASE-01*")).read_text())
    q = build_query(alert)
    assert "ACCT-EXT-DE-5521" in q and "148000" in q and "Brightwave" in q


def test_max_per_doc_caps_chunks_per_file():
    retriever = HybridRetriever(build_chunks(DEFAULT_DOCS_DIR), mode="bm25")
    results = retriever.search("Redfern Auto Parts cash deposits", top_k=10, max_per_doc=1)
    files = [r.chunk.file_name for r in results]
    assert len(files) == len(set(files))


def test_build_queries_adds_registry_and_ownership_queries_per_company():
    from src.retrieve import build_queries
    alert = TransactionAlert.model_validate_json(next((ROOT / "data" / "transactions").glob("CASE-01*")).read_text())
    queries = build_queries(alert, entity_weight=0.25)
    assert queries[0][1] == 1.0 and len(queries) == 1 + 2 * 2  # main + 2 hints x 2 companies
    assert any("company registration extract" in q and "Vendor ABC" in q for q, _ in queries)
    assert len(build_queries(alert, entity_weight=0)) == 1


def test_per_company_queries_surface_registry_and_structure_documents():
    """Registry / ownership documents contain no amounts or account numbers, so only the per-company queries find them."""
    from src.retrieve import run_alert_query
    golden = GoldenCaseSet.model_validate_json((ROOT / "eval" / "golden_cases.json").read_text(encoding="utf-8"))
    retriever = HybridRetriever(build_chunks(DEFAULT_DOCS_DIR), mode="bm25")
    wanted = ("company_registration_", "company_structure_")

    def hits(weight):
        found = 0
        for case in golden.cases:
            files = {r.chunk.file_name for r in run_alert_query(retriever, case.transaction, 5, 30, 2, weight)}
            found += sum(f in files for f in case.expected_reference_files if f.startswith(wanted))
        return found

    assert hits(0.25) > hits(0.0)

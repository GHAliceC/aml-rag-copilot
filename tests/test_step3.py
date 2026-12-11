"""Step 3 tests: re-ranking plumbing, grounding checks, retry/degrade behaviour and an end-to-end run with a scripted LLM."""

import json
from pathlib import Path

from src.generator import (
    SYSTEM_PROMPT,
    build_user_prompt,
    generate_assessment,
    numeric_tokens,
    parse_json_object,
    render_markdown,
    resolve_assessment,
)
from src.ingest import DEFAULT_DOCS_DIR, build_chunks
from src.retrieve import CrossEncoderReranker, HybridRetriever, retrieve_for_alert, tokenize
from src.schemas import RetrievedChunk, TransactionAlert

ROOT = Path(__file__).resolve().parent.parent
ALERT = TransactionAlert.model_validate_json(next((ROOT / "data" / "transactions").glob("CASE-01*")).read_text())


def _lexical_score(pairs):
    """Stand-in for a cross-encoder: counts shared tokens between query and passage."""
    return [float(len(set(tokenize(q)) & set(tokenize(p)))) for q, p in pairs]


def _context(top_k=8):
    retriever = HybridRetriever(build_chunks(DEFAULT_DOCS_DIR), mode="bm25")
    return retrieve_for_alert(retriever, ALERT, top_k=top_k)


def _good_reply(context, **overrides):
    """A valid model answer built from real chunks of the context (first contract chunk + first invoice chunk)."""
    contract = next(r.chunk for r in context if r.chunk.file_name == "contract_vendor_abc.md")
    invoice = next(r.chunk for r in context if r.chunk.file_name.startswith("invoice_vendor_abc"))
    reply = {
        "risk_level": "Low", "suspicion_score": 0.1, "evidence_status": "sufficient", "needs_human_review": False,
        "summary": "The payment of EUR 148000 matches the invoice and stays within the contract limit.",
        "red_flags": [],
        "references": [
            {"chunk_id": contract.chunk_id, "excerpt": contract.text[:90], "relevance_reason": "Contract terms", "stance": "supports_legitimacy"},
            {"chunk_id": invoice.chunk_id, "excerpt": invoice.text[:60], "relevance_reason": "Matching invoice", "stance": "supports_legitimacy"},
        ],
        "missing_evidence": [], "review_reason": None,
    }
    reply.update(overrides)
    return reply


class ScriptedLLM:
    """Returns pre-set replies in order and records every user prompt."""

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def complete(self, system, user):
        self.prompts.append(user)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return reply if isinstance(reply, str) else json.dumps(reply)


# ---------------- re-ranking ---------------- #
def test_reranker_orders_by_score_and_caps_chunks_per_file():
    pool = retrieve_for_alert(HybridRetriever(build_chunks(DEFAULT_DOCS_DIR), mode="bm25"), ALERT, top_k=30, max_per_doc=None)
    out = CrossEncoderReranker(score_fn=_lexical_score).rerank(["Vendor ABC quarterly fee"], pool, top_k=6, max_per_doc=1)
    assert len(out) == 6 and len({r.chunk.file_name for r in out}) == 6
    scores = [r.rerank_score for r in out]
    assert all(s is not None for s in scores) and scores == sorted(scores, reverse=True)


def test_reranker_scores_each_chunk_against_every_query_and_keeps_the_best():
    pool = _context(4)
    seen = []
    def spy(pairs):
        seen.extend(pairs)
        return [1.0 if "registration" in q else 0.0 for q, _ in pairs]
    out = CrossEncoderReranker(score_fn=spy).rerank(["payment query", "company registration extract X"], pool, top_k=4)
    assert len(seen) == 2 * len(pool) and all(r.rerank_score == 1.0 for r in out)


# ---------------- parsing and number helpers ---------------- #
def test_parse_json_object_tolerates_fences_and_surrounding_text():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('Here you go: {"a": 1} Thanks!') == {"a": 1}


def test_numeric_tokens_normalise_amounts_and_ignore_small_numbers():
    assert numeric_tokens("EUR 148,000.00 on 2026-11-17, 30 days, 5 deposits") >= {"148000", "2026"}
    assert "30" not in numeric_tokens("30 days") and "5" not in numeric_tokens("5 deposits")


# ---------------- verification ---------------- #
def test_valid_answer_resolves_and_locations_come_from_the_chunk_not_the_model():
    ctx = _context(); by_id = {r.chunk.chunk_id: r.chunk for r in ctx}
    reply = _good_reply(ctx)
    reply["references"][0]["file_name"] = "invented_file.md"  # a model trying to invent a location
    payload, problems = resolve_assessment(reply, ALERT, by_id)
    assert problems == []
    first = payload["references"][0]
    assert first["file_name"] == by_id[first["chunk_id"]].file_name != "invented_file.md"


def test_unknown_chunk_id_and_non_verbatim_excerpt_are_rejected():
    ctx = _context(); by_id = {r.chunk.chunk_id: r.chunk for r in ctx}
    reply = _good_reply(ctx)
    reply["references"][0]["chunk_id"] = "contract_made_up#c0"
    reply["references"][1]["excerpt"] = "The invoice says something that is not in the document at all."
    _, problems = resolve_assessment(reply, ALERT, by_id)
    assert any("not in the provided context" in p for p in problems)
    assert any("verbatim" in p for p in problems)


def test_numbers_not_present_anywhere_are_flagged():
    ctx = _context(); by_id = {r.chunk.chunk_id: r.chunk for r in ctx}
    _, problems = resolve_assessment(_good_reply(ctx, summary="The payment of EUR 987654 is fine."), ALERT, by_id)
    assert any("987654" in p for p in problems)


def test_low_risk_is_not_allowed_when_evidence_is_not_sufficient():
    ctx = _context(); by_id = {r.chunk.chunk_id: r.chunk for r in ctx}
    reply = _good_reply(ctx, evidence_status="insufficient", needs_human_review=True, review_reason="x", missing_evidence=["contract"])
    _, problems = resolve_assessment(reply, ALERT, by_id)
    assert any("must not be Low" in p for p in problems)


def test_red_flag_must_cite_a_valid_reference():
    ctx = _context(); by_id = {r.chunk.chunk_id: r.chunk for r in ctx}
    reply = _good_reply(ctx, red_flags=[{"type": "structuring", "description": "d", "reference_chunk_ids": ["nope#c9"]}])
    _, problems = resolve_assessment(reply, ALERT, by_id)
    assert any("red_flags[0]" in p for p in problems)


# ---------------- retry and degrade ---------------- #
def test_rejected_answer_is_retried_with_feedback_and_then_accepted():
    ctx = _context()
    bad = _good_reply(ctx, summary="The payment of EUR 987654 is fine.")
    llm = ScriptedLLM(bad, _good_reply(ctx))
    result = generate_assessment(ALERT, ctx, llm)
    assert result.trace.attempts == 2 and not result.trace.degraded
    assert "REJECTED" in llm.prompts[1] and "987654" in llm.prompts[1]
    assert result.assessment.risk_level.value == "Low"


def test_non_json_reply_counts_as_a_failed_attempt():
    ctx = _context()
    result = generate_assessment(ALERT, ctx, ScriptedLLM("Sorry, I cannot help.", _good_reply(ctx)))
    assert result.trace.attempts == 2 and not result.trace.degraded


def test_answer_that_never_passes_is_degraded_and_forces_human_review():
    ctx = _context()
    llm = ScriptedLLM(_good_reply(ctx, summary="The payment of EUR 987654 is fine."))
    result = generate_assessment(ALERT, ctx, llm, max_retries=2)
    a = result.assessment
    assert result.trace.degraded and result.trace.attempts == 3
    assert a.needs_human_review and a.evidence_status.value != "sufficient" and a.risk_level.value != "Low"
    assert a.missing_evidence and a.review_reason


def test_unparseable_answers_produce_the_minimal_fallback():
    ctx = _context()
    result = generate_assessment(ALERT, ctx, ScriptedLLM("not json"), max_retries=1)
    a = result.assessment
    assert result.trace.degraded and a.needs_human_review and a.references == []


# ---------------- end to end + rendering ---------------- #
def test_end_to_end_with_reranker_and_scripted_llm_produces_verbatim_cited_assessment():
    retriever = HybridRetriever(build_chunks(DEFAULT_DOCS_DIR), mode="bm25")
    reranker = CrossEncoderReranker(score_fn=_lexical_score)
    ctx = retrieve_for_alert(retriever, ALERT, top_k=8, reranker=reranker)
    assert all(r.rerank_score is not None for r in ctx)
    a = generate_assessment(ALERT, ctx, ScriptedLLM(_good_reply(ctx))).assessment
    assert a.transaction_id == ALERT.transaction_id
    for ref in a.references:
        source = (DEFAULT_DOCS_DIR / ref.file_name).read_text(encoding="utf-8")
        assert " ".join(ref.excerpt.split()) in " ".join(source.split())


def test_prompt_lists_chunk_ids_and_markdown_shows_file_and_excerpt():
    ctx = _context()
    prompt = build_user_prompt(ALERT, ctx)
    assert all(r.chunk.chunk_id in prompt for r in ctx) and "Never write file names" in SYSTEM_PROMPT
    a = generate_assessment(ALERT, ctx, ScriptedLLM(_good_reply(ctx))).assessment
    md = render_markdown(a, ALERT)
    assert "contract_vendor_abc.md" in md and a.references[0].excerpt in md and "## References" in md


def test_schema_rule_violations_are_fed_back_to_the_model():
    ctx = _context()
    high_without_review = _good_reply(ctx, risk_level="High", suspicion_score=0.9, needs_human_review=False)
    llm = ScriptedLLM(high_without_review, _good_reply(ctx))
    result = generate_assessment(ALERT, ctx, llm)
    assert result.trace.attempts == 2 and "schema:" in llm.prompts[1] and "High risk" in llm.prompts[1]

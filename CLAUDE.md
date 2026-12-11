# CLAUDE.md -- AML RAG Copilot Project Guidelines

## 1. Project Goal

Given a **suspicious transaction alert (`TransactionAlert`)**, retrieve evidence from a local compliance document library (KYC, contracts, statement explanations, corporate registration documents) and output a structured, **source-cited** assessment (`AMLAssessment`):

- `risk_level` (Low / Medium / High) + `suspicion_score`
- `red_flags`, `summary`
- `references` (file name, chunk, page/section, verbatim excerpt, relevance reason)
- `evidence_status`, `missing_evidence`, `needs_human_review`

**This is a prototype to assist compliance reviewers, not an automated decision system.** All data is synthetic; never introduce real customer information.

## 2. Directory Layout and Responsibilities

```
data/transactions/       Synthetic transaction alerts (JSON); must be parseable by TransactionAlert
data/compliance_docs/    Synthetic compliance documents (md/txt/pdf)
eval/golden_cases.json   50 test cases (CASE-01..10 hand-written, CASE-11..50 generated); must be parseable by GoldenCaseSet
scripts/                 generate_synthetic_data.py (builds CASE-11..50) and validate_data.py (integrity checks)
tests/                   pytest suites: test_data.py, test_step2.py, test_step3.py
docs/                    design notes (step3_generation.md)
src/schemas.py           Data contract (frozen, see Section 4)
src/ingest.py            Parsing + chunking -> DocumentChunk
src/retrieve.py          BM25 + Dense hybrid retrieval -> Cross-Encoder rerank
src/generator.py         Structured generation of AMLAssessment
src/evaluate.py          Evaluation script
app.py                   FastAPI / CLI demo
```

## 3. Development Roadmap (proceed step by step; do not implement ahead)

| Step | Scope | Acceptance criteria |
|------|-------|---------------------|
| 1 | Schema, synthetic data, skeleton | All JSON files pass Pydantic validation |
| 2 | ingest + hybrid retrieval | `python -m src.retrieve eval`: mean file-level Recall@10 >= 0.98 on the 50 golden cases (BM25 alone measures 0.993; hybrid must not be worse) |
| 3 | Rerank + structured generation | 100% of outputs pass `AMLAssessment` validation **and** the grounding checks in `generator.py` (verbatim excerpts, valid chunk ids, no ungrounded numbers); failures degrade to human review. See `docs/step3_generation.md` |
| 4 | Evaluation script | Reports retrieval recall / faithfulness / classification accuracy |
| 5 | FastAPI + demo + README | One command runs the demo end to end |

After completing each step, stop and report; wait for confirmation before moving to the next.

## 4. Schema Change Rules (important)

- `src/schemas.py` is the single source of truth. **Do not change field names, types, or enum values without explicit permission.**
- If a change is truly necessary: explain the reason and impact -> bump `SCHEMA_VERSION` -> update synthetic data and golden cases -> only then change code.
- All models use `extra="forbid"`. LLM output must go through `AMLAssessment.model_validate()` first; on failure, retry (at most 2 times); if it still fails, return a degraded result with `needs_human_review=True`. **Never swallow the exception.**

## 5. Anti-Hallucination Hard Constraints (core principles)

1. **Every factual statement must come from a retrieved chunk.** Amounts, dates, names, and contract terms in `summary` must be findable in the `excerpt` of the `references`.
2. `ReferenceItem.excerpt` must be a **verbatim substring** of the corresponding chunk: no paraphrasing, no stitching together text from multiple places.
3. `file_name` / `chunk_id` may only come from retrieval results. **Never fabricate file names or page numbers.**
4. When evidence is insufficient: set `evidence_status=insufficient`, state what is missing in `missing_evidence`, and set `needs_human_review=True`. **Prefer abstaining over fabricating.**
5. When documents contradict each other or only outdated information exists (former legal representative, expired limit): set `evidence_status=conflicting`; do not force a Low rating.
6. Do not substitute the model's own "common knowledge" for document evidence when judging a specific customer's business.
7. The prompt must state explicitly: answer only from the content inside `<context>`; if the context is insufficient, output an insufficient-evidence status.

## 6. Tech Stack and Conventions

- Python 3.11+, Pydantic v2, complete type annotations required.
- Retrieval: in-house Okapi BM25 (`src/retrieve.py`, no dependency) + `sentence-transformers` (local embeddings, default `BAAI/bge-small-en-v1.5`) with numpy cosine search (no vector DB needed at this scale), fused with Reciprocal Rank Fusion, plus per-company registry/ownership queries (`--entity-weight`); rerank with a Cross-Encoder (e.g., bge-reranker) in Step 3.
- Chunking: sections shorter than `--min-chars` (default 400) are merged so every chunk carries real evidence (`src/ingest.py`).
- All LLM calls are wrapped in `generator.py`; model name and API key come from environment variables. **Never hard-code secrets.**
- Default `temperature=0` for reproducible evaluation; fix random seeds.
- Use `logging` for diagnostics, not `print` (except for final CLI output).
- Dependencies go in `requirements.txt`; explain the reason for any new dependency in your report.

## 7. Synthetic Data Guidelines

- The dataset has exactly **50 cases**: 15 `legitimate` / 20 `suspicious` / 15 `insufficient` (insufficient or conflicting evidence). CASE-01..10 are hand-written and must not be edited by the generator; CASE-11..50 come from `scripts/generate_synthetic_data.py` (fixed seed, reproducible).
- Each case includes: a transaction JSON + 1-4 related documents + at least 1 **distractor document** (a similarly named but unrelated entity, to test retrieval precision).
- Documents must have locatable structure (Markdown headings / PDF pages) so citations can be verified.
- All names, account numbers, and companies are fictional; use obvious test formats for accounts (e.g., `ACCT-000123`).
- `insufficient` cases must be deliberately designed: expired contracts, former legal representatives, lapsed limits, or mutually contradictory documents.

## 8. Evaluation Metrics (Step 4)

- **Retrieval Recall@k**: whether `expected_reference_files` appear in the top-k.
- **Citation Faithfulness**: whether each `excerpt` is a verbatim substring of its chunk (deterministic check).
- **Groundedness**: whether key numbers/entities in `summary` can be found in the references (rule-based check + optional LLM-as-judge).
- **Decision Accuracy**: agreement of `risk_level`, `evidence_status`, and `needs_human_review` with the golden labels.
- **Abstention Rate**: correct escalation rate on `insufficient` cases (should be close to 100%).
- Evaluation must be reproducible via `python -m src.evaluate` and emit both JSON and Markdown reports.

## 9. Working Style

- Read this file and `src/schemas.py` before writing code.
- Briefly state your plan before making changes; after changes, run validation and tests and report the results.
- When uncertain, ask; do not expand scope on your own (e.g., adding a database, authentication, or a complex frontend).
- Keep code small and clear; favor readability and verifiability over feature accumulation.
- Commit message format: `step{N}: <short description>`.

## 10. Non-Goals (not in v0.1)

Real-time streaming monitoring, real data integration, user permission system, multilingual documents, model fine-tuning, production deployment.

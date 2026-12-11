# Step 3: Re-ranking and Grounded Assessment Generation

This step turns retrieved evidence into a structured `AMLAssessment` (risk level, red flags, summary, references)
that a compliance reviewer can verify line by line. The design goal is simple: **the system may be unsure, but it
must never sound surer than its evidence.**

## Pipeline

```
TransactionAlert
  -> hybrid retrieval (BM25 + dense, RRF)  + per-company queries        src/retrieve.py
  -> pool of 30 chunks -> cross-encoder re-rank -> top 8 chunks         src/retrieve.py
  -> prompt (transaction + numbered chunks) -> LLM returns JSON         src/generator.py
  -> resolve + verify (retry with feedback, max 2 retries)              src/generator.py
  -> AMLAssessment (JSON) + Markdown report
```

## What the model is allowed to say

The model returns only: `risk_level`, `suspicion_score`, `evidence_status`, `summary`, `red_flags`, `references`,
`missing_evidence`, `needs_human_review`, `review_reason`.

For each reference it returns a `chunk_id`, a verbatim `excerpt`, a `relevance_reason` and a `stance`.
**It never writes file names, document ids, pages or sections.** `generator.py` copies those from the retrieved chunk,
so a location can only be one that really exists.

## Verification (every answer, every attempt)

| Check | Failure means | Why it matters |
|---|---|---|
| `chunk_id` is in the provided context | invented source | blocks fabricated citations |
| `excerpt` is a whitespace-normalised substring of that chunk | paraphrased or invented quote | citations are checkable by search |
| Numbers of 4+ digits in `summary` / red flags appear in the transaction or context | invented amount, date or id | blocks made-up figures |
| Red flags cite only valid references | unsupported red flag | every flag is traceable |
| `Low` risk is rejected when evidence is `insufficient` / `conflicting` | false reassurance | absence of support is not support |
| Schema rules in `schemas.py` (High risk needs review, missing evidence listed, ...) | inconsistent output | encoded contract |

A rejected answer is sent back to the model with the exact list of problems (up to 2 retries).
If it still fails:

1. **Salvage**: keep only verified references, downgrade `evidence_status` to `insufficient`, never `Low`, force `needs_human_review=True`, and record the reason in `missing_evidence`.
2. **Fallback**: if there is nothing parseable at all, return a minimal `Medium` / `insufficient` / human-review result.

An unverified answer is never passed through as-is, and `GenerationTrace` records every rejection reason.

## Chunking matters for generation

Very short chunks (a bare title, "## 1. Parties") waste context slots; the clause that decides a case (for example
the contract's purchase limit) can fall outside the top-k. `ingest.py` therefore merges chunks shorter than
`--min-chars` (default 400) with the next section. Measured with BM25 on the 50 golden cases, k=8:

| `--min-chars` | Share of expected files' text that reaches the context | File-level recall |
|---|---|---|
| 0 (no merging) | 0.38 | 0.967 |
| 250 | 0.77 | 0.940 |
| **400 (default)** | **0.92** | **0.973** |

The merged chunks are larger (average about 550 characters), which is also a better size for the embedding model and
the cross-encoder than a bare heading.

## Per-company queries

Registry and ownership documents contain no amounts or account numbers, so a transaction-shaped query does not find them.
`retrieve.py` adds two queries per company ("company registration extract <name>", "corporate structure shareholders
beneficial owners directors <name>") and merges the results with weight `--entity-weight` (default 0.25). On the 50 cases
this finds 22 of 22 expected registration/structure documents at k=8, against 18 of 22 without it. The cost is precision at
very small k (mean recall at k=5 falls from 0.94 to 0.90), which is why the weight is small. The cross-encoder scores each
chunk against all of these queries and keeps its best score, so these documents survive re-ranking.

## Running it

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...            # model: --llm-model or $AML_LLM_MODEL

# See exactly what the model would receive (no API call)
python -m src.generator --txn data/transactions/CASE-07_TXN-2026-0011.json --mode bm25 --no-rerank --dry-run

# Full run (hybrid retrieval + cross-encoder + LLM)
python -m src.generator --txn data/transactions/CASE-07_TXN-2026-0011.json --out out/case07.json --md out/case07.md

# Lightweight run without downloading any retrieval model
python -m src.generator --txn data/transactions/CASE-07_TXN-2026-0011.json --mode bm25 --no-rerank

# Does re-ranking help retrieval? (compare with and without)
python -m src.retrieve eval --mode hybrid --ks 5,8,10
python -m src.retrieve eval --mode hybrid --ks 5,8,10 --rerank
```

## Known limits

- Number grounding only covers numbers of 4+ digits; names and dates written in words are not checked automatically
  (Step 4 adds an LLM-as-judge option).
- The re-ranker scores each chunk against the transaction query and the per-company queries and keeps the best score;
  whether this beats plain hybrid ranking is measured with `eval --rerank`, not assumed.
- A verbatim excerpt proves the quote exists, not that the model interpreted it correctly. That is what the
  golden-case decision accuracy in Step 4 measures.

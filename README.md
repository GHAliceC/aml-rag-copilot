# AML RAG Copilot

A prototype that helps a compliance reviewer assess a **flagged transaction**. Given one `TransactionAlert`, it finds
supporting evidence in a local library of compliance documents (KYC profiles, company structure, company registration
extracts, contracts, invoices, ...) and produces a **structured assessment** with a risk level, red flags, a short summary and
**verifiable references** (file, section/page, verbatim excerpt, reason).

> **Scope.** Everything here is synthetic. The system assists a human reviewer; it never makes the final decision, and when
> the evidence is missing or contradictory it says so and escalates instead of guessing.

Status: **Steps 1-3 are implemented** (data contract and dataset, hybrid retrieval, re-ranking and grounded generation).
Step 4 (evaluation script) and Step 5 (FastAPI / demo) are not built yet.

---

## 1. How it works

```
 TransactionAlert (JSON)
        |
        v
 [Step 2a] ingest.py     parse .md/.txt/.pdf -> chunks (file, section/page, character offsets)
        |
        v
 [Step 2b] retrieve.py   BM25 (exact ids, names, amounts) + dense embeddings (meaning)
        |                merged with Reciprocal Rank Fusion; extra per-company queries find registry/ownership files
        v
 [Step 3a] retrieve.py   cross-encoder re-ranks a pool of ~30 chunks -> top 8
        |
        v
 [Step 3b] generator.py  LLM returns JSON (chunk ids + verbatim excerpts only)
        |                -> verify -> retry with feedback -> AMLAssessment  (or a safe "human review" fallback)
        v
 AMLAssessment (JSON)  +  Markdown report for the reviewer
```

The output contract is defined once, in `src/schemas.py`; every stage uses those models.

---

## 2. Repository layout

```
aml-rag-copilot/
├── README.md                     this file
├── CLAUDE.md                     project rules for Claude Code (schema freeze, anti-hallucination rules, roadmap)
├── Makefile                      shortcuts for the commands below (optional)
├── requirements.txt  pytest.ini  .gitignore
├── data/
│   ├── README.md                 how the dataset is designed and how to extend it
│   ├── cases.md                  table of all 50 cases (pattern, labels, one-line scenario)
│   ├── transactions/             50 alerts, one JSON per case: CASE-NN_TXN-....json
│   ├── compliance_docs/          253 Markdown documents (KYC, structure, registration, contracts, ...)
│   └── generated_docs_manifest.txt   names of generated documents (lets the generator clean up after itself)
├── eval/
│   └── golden_cases.json         ground truth for all 50 cases
├── src/
│   ├── schemas.py                Pydantic data contract (input alert, chunk, reference, assessment, golden case)
│   ├── ingest.py                 Step 2a: parsing and chunking
│   ├── retrieve.py               Steps 2b + 3a: hybrid retrieval, per-company queries, cross-encoder re-ranking, retrieval eval
│   └── generator.py              Step 3b: prompt, LLM call, verification, retry, degraded fallback, Markdown rendering
├── scripts/
│   ├── generate_synthetic_data.py   builds CASE-11..50 (documents, alerts, labels); deterministic
│   └── validate_data.py             integrity checks over transactions, documents and golden cases
├── tests/                        test_data.py, test_step2.py, test_step3.py (37 tests, no network needed)
└── docs/
    └── step3_generation.md       design notes for re-ranking and grounded generation
```

---

## 3. The dataset: 50 cases

| | Count | What it tests |
|---|---|---|
| **legitimate** | 15 | A large or unusual payment that IS explained by documents (false positives). Expected: Low risk, no review. |
| **suspicious** | 20 | Structuring, shell beneficiaries, profile mismatch, pass-through accounts, related-party fees, undisclosed ownership change, over-contract payments, high-risk jurisdiction. Expected: High (or Medium) with review. |
| **insufficient** | 15 | Expired contracts, changed bank details, a counterparty dissolved per the registry, an expired power of attorney, stale KYC. The right answer is "cannot confirm; escalate". |

- CASE-01 to CASE-10 are hand-written. CASE-11 to CASE-50 are generated with a fixed seed from the scenario patterns listed in data/README.md.
- Every case has KYC, company structure and company registration documents plus scenario-specific evidence, and at least one
  **distractor** (a document about a different entity with a similar name or amount) listed under `forbidden_files`.
- Full table: [`data/cases.md`](data/cases.md). Design details: [`data/README.md`](data/README.md).

---

## 4. Setup

Requirements: Python 3.11+. Disk/RAM for two small models (about 0.5 GB) if you use hybrid retrieval and re-ranking.
An Anthropic API key is needed **only** for the final LLM step; everything else runs locally.

```bash
cd aml-rag-copilot
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # pydantic, numpy, sentence-transformers, pypdf, anthropic, pytest
```

Always run commands **from the repository root** (the `src` package is imported as `src.<module>`).

---

## 5. Step-by-step: running the pipeline

### Step 0 - Verify the environment (no models, no network, ~1 s)

```bash
python scripts/validate_data.py
python -m pytest -q
```

Expected: `All good: 50 transactions, 50 golden cases, 253 documents (...)` and `37 passed`.
`validate_data.py` checks that every transaction parses, every file named in a golden case exists, no file is both "expected"
and "forbidden", and every transaction file matches its golden case.

### Step 1 - Look at the data contract and the data

```bash
python -c "import json; c = json.load(open('eval/golden_cases.json'))['cases'][6]; print(c['case_id'], c['category'], c['expected_risk_level'], c['expected_evidence_status']); print('expected:', c['expected_reference_files']); print('distractor:', c['forbidden_files'])"
cat data/transactions/CASE-07_TXN-2026-0011.json
```

`src/schemas.py` is the single source of truth for every JSON shape (input alert, chunk, reference, assessment, golden case).

### Step 2a - Parse and chunk the documents

```bash
python -m src.ingest                 # prints statistics, writes data/index/chunks.jsonl
python -m src.ingest --show | head   # also lists every chunk: id, section, preview
```

Real output: `Parsed 253 documents into 367 chunks (chars per chunk: min=245, avg=546, max=1011)`.
Sections shorter than `--min-chars` (default 400) are merged with the next one, so each chunk carries real evidence.
Each chunk keeps `char_start` / `char_end`, so `file_text[char_start:char_end] == chunk.text` always holds.

### Step 2b - Retrieve evidence for one transaction

```bash
# keyword-only: instant, no model download
python -m src.retrieve search --mode bm25 --txn data/transactions/CASE-07_TXN-2026-0011.json --top-k 5

# BM25 + dense embeddings (first run downloads BAAI/bge-small-en-v1.5; embeddings are cached in data/index/)
python -m src.retrieve search --mode hybrid --txn data/transactions/CASE-07_TXN-2026-0011.json --top-k 5

# free-text query instead of a transaction file
python -m src.retrieve search --mode bm25 --query "Norlund Steel purchase limit per quarter"

# machine-readable output
python -m src.retrieve search --mode bm25 --txn data/transactions/CASE-07_TXN-2026-0011.json --json
```

Each hit shows `rrf` (fused score), the raw `bm25` / `dense` scores, the file, chunk id, section and a snippet.
For a transaction input the command first prints the queries it ran: the main transaction query plus two per-company queries
for each company.

### Step 2b - Measure retrieval quality on all 50 cases

```bash
python -m src.retrieve eval --mode bm25 --ks 5,8,10                 # keyword only
python -m src.retrieve eval --mode hybrid --ks 5,8,10               # BM25 + dense
python -m src.retrieve eval --mode hybrid --rerank --ks 5,8,10      # + cross-encoder (Step 3a)
python -m src.retrieve eval --mode bm25 --out out/retrieval_report.json    # also save the full report
```

Metrics (file level): **recall** = share of `expected_reference_files` found in the top-k chunks; **text coverage** = share of
those files' text that actually reaches the context; **distractor** = cases where a `forbidden_files` document appears in the top-k.
Real BM25-only result on the 50 cases:

| k | mean recall | text coverage | cases fully covered | cases with a distractor |
|---|---|---|---|---|
| 5 | 0.905 | 0.774 | 38/50 | 25/50 |
| 8 | 0.987 | 0.945 | 48/50 | 42/50 |
| 10 | 0.993 | 0.973 | 49/50 | 48/50 |

Hybrid and re-ranked numbers are **not measured yet** (they need the models); run the two commands above to get them.
A distractor in the top-k is expected at retrieval time; removing it is the re-ranker's job.

### Step 3a - Re-ranking

Re-ranking is the `--rerank` flag on the retrieval commands and the default in the generator. The retriever first returns a pool of
`--pool` chunks (default 30); a cross-encoder (`BAAI/bge-reranker-base`) scores each chunk against the transaction query **and**
the per-company queries, keeps the best score, and returns the top `--top-k` chunks (at most `--max-per-doc` per file).

### Step 3b - Generate a grounded assessment

```bash
# 1) See exactly what the model would receive. No API key, no download (keyword retrieval, no re-rank).
python -m src.generator --txn data/transactions/CASE-07_TXN-2026-0011.json --mode bm25 --no-rerank --dry-run

# 2) Full run: hybrid retrieval + cross-encoder + LLM (needs a key and the two models)
export ANTHROPIC_API_KEY=sk-...                      # Windows PowerShell: $env:ANTHROPIC_API_KEY="sk-..."
python -m src.generator --txn data/transactions/CASE-07_TXN-2026-0011.json --out out/case07.json --md out/case07.md

# 3) Lightweight run: keyword retrieval, no re-ranking, only the LLM call
python -m src.generator --txn data/transactions/CASE-07_TXN-2026-0011.json --mode bm25 --no-rerank

# Choose the model: --llm-model <name>  or  export AML_LLM_MODEL=<name>   (default: claude-sonnet-5-5)
```

Output: the `AMLAssessment` JSON and a Markdown report (`--format json|markdown|both`). If an answer cannot be verified after the
retries, the program prints `warning: output was degraded ...` and returns a result that requires human review.
How the verification works: [`docs/step3_generation.md`](docs/step3_generation.md).

### Regenerating the data (optional)

```bash
python scripts/generate_synthetic_data.py     # rewrites CASE-11..50, eval/golden_cases.json, data/cases.md
python scripts/validate_data.py
```

CASE-01..10 are read from `eval/golden_cases.json` and kept untouched. The seed is fixed, so the output is byte-identical every time.

### Shortcuts

`make help` lists them: `make validate`, `make test`, `make eval-bm25`, `make dry-run`, `make assess`, `make offline-check`
(validate + tests + keyword evaluation, everything that works without network access).

---

## 6. Command reference

**`python -m src.ingest`**: `--docs-dir`, `--out`, `--max-chars` (1200), `--min-chars` (400), `--show`, `-v`.

**`python -m src.retrieve search|eval`** (shared flags):

| Flag | Default | Meaning |
|---|---|---|
| `--mode bm25\|dense\|hybrid` | hybrid | which rankers to use |
| `--model` | BAAI/bge-small-en-v1.5 | embedding model for dense/hybrid |
| `--entity-weight` | 0.25 | weight of the per-company registry/ownership queries; `0` disables them |
| `--max-per-doc` | 2 | at most this many chunks per file in the final list; `0` disables the cap |
| `--candidates` | 30 | depth each ranker contributes to the fusion |
| `--rerank`, `--reranker-model`, `--pool` | off, bge-reranker-base, 30 | cross-encoder re-ranking |
| `--min-chars`, `--max-chars` | 400, 1200 | chunking, see `src.ingest` |

`search` also takes `--txn FILE` or `--query TEXT`, `--top-k` (5), `--json`. `eval` also takes `--golden` (eval/golden_cases.json),
`--ks` (5,8,10), `--out FILE`, `--fail-under X` (exit 1 if mean recall at the largest k is below X; useful in CI).

**`python -m src.generator`**: `--txn FILE` (required), the retrieval flags above (`--mode`, `--no-rerank`, `--pool`, ...),
`--top-k` (8 chunks given to the LLM), `--llm-model`, `--max-retries` (2), `--dry-run`, `--format`, `--out`, `--md`.

Exit codes: `0` success, `2` a missing dependency, file or API key (the message says what to install or set).

---

## 7. Design decisions worth knowing

- **Anti-hallucination by construction.** The LLM returns only `chunk_id` + a verbatim excerpt; the code fills in file name,
  page and section. Excerpts must be exact substrings of the chunk, numbers in the summary must exist in the inputs, and
  "Low risk" is refused when evidence is insufficient. Failures are retried, then degraded to human review.
- **Two retrievers.** BM25 is exact (account numbers, invoice ids, amounts); embeddings are semantic. RRF merges them without
  calibrating score scales.
- **Per-company queries.** Registry and ownership documents contain no amounts or account numbers, so a transaction query
  cannot find them. Extra queries by company name fix that: they find 22 of 22 expected registration/structure documents at k=8
  instead of 18 of 22, at some cost in precision at k=5.
- **Chunk merging.** Tiny chunks (a bare title) wasted retrieval slots and hid decisive clauses; merging raised the share of
  evidence text reaching the context from 0.38 to 0.92 (k=8) with no loss of recall.
- **Reproducibility.** Fixed seeds, deterministic generation, cached embeddings, `temperature=0`.

---

## 8. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | run from the repository root, or use `python -m ...` as shown |
| `error: Dense retrieval needs sentence-transformers` | `pip install sentence-transformers`, or add `--mode bm25` |
| `error: Re-ranking needs sentence-transformers` | same, or add `--no-rerank` / drop `--rerank` |
| `error: ANTHROPIC_API_KEY is not set` | export the key, or use `--dry-run` to inspect the prompt |
| `error: Generation needs the Anthropic SDK` | `pip install anthropic` |
| First hybrid run is slow | the embedding model is downloading; embeddings are cached in `data/index/` afterwards |
| `warning: output was degraded ...` | the model's answer failed verification after all retries; the result needs human review (see `docs/step3_generation.md`) |
| `doc_id collision` from ingest | two files in `data/compliance_docs/` share a name except the extension |

---

## 9. Roadmap

| Step | Status |
|---|---|
| 1. Data contract, synthetic dataset, repo skeleton | done |
| 2. Parsing and hybrid retrieval | done (BM25 measured; hybrid to be measured on your machine) |
| 3. Re-ranking and grounded generation | done (LLM and cross-encoder paths not yet run against real models) |
| 4. Evaluation: recall, citation faithfulness, groundedness, decision accuracy, abstention rate | next |
| 5. FastAPI / CLI demo, architecture diagram, write-up | planned |

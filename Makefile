# Convenience wrapper around the commands in README.md. Everything here is a plain `python ...` call,
# so you can always run the underlying command directly. Override the interpreter with: make PY=python3.11 <target>
PY ?= python
TXN ?= data/transactions/CASE-07_TXN-2026-0011.json

.PHONY: help setup validate test regen ingest search eval-bm25 eval-hybrid eval-rerank dry-run assess offline-check

help:               ## list the targets
	@grep -E '^[a-z0-9-]+:.*##' Makefile | sed 's/:.*##/ -/'

setup:              ## create .venv and install requirements (then: source .venv/bin/activate)
	python -m venv .venv && .venv/bin/pip install -r requirements.txt

validate:           ## Step 1: check that all transactions / documents / golden cases are consistent
	$(PY) scripts/validate_data.py

test:               ## run the unit tests (no model download, no API key needed)
	$(PY) -m pytest -q

regen:              ## regenerate CASE-11..50 and eval/golden_cases.json (deterministic)
	$(PY) scripts/generate_synthetic_data.py

ingest:             ## Step 2a: parse and chunk the documents, print statistics
	$(PY) -m src.ingest

search:             ## Step 2b: retrieve for one transaction (default mode hybrid; TXN=path to change the alert)
	$(PY) -m src.retrieve search --txn $(TXN) --top-k 5

eval-bm25:          ## Step 2b: Recall@k on all 50 cases, keyword retrieval only (no model download)
	$(PY) -m src.retrieve eval --mode bm25 --ks 5,8,10

eval-hybrid:        ## Step 2b: same with BM25 + dense embeddings (downloads bge-small on first run)
	$(PY) -m src.retrieve eval --mode hybrid --ks 5,8,10

eval-rerank:        ## Step 3a: hybrid + cross-encoder re-ranking (downloads bge-reranker on first run)
	$(PY) -m src.retrieve eval --mode hybrid --rerank --ks 5,8,10

dry-run:            ## Step 3b: print the exact prompt the LLM would receive (no API key needed, keyword retrieval)
	$(PY) -m src.generator --txn $(TXN) --mode bm25 --no-rerank --dry-run

assess:             ## Step 3b: full pipeline incl. LLM call (needs ANTHROPIC_API_KEY); writes out/assessment.{json,md}
	$(PY) -m src.generator --txn $(TXN) --out out/assessment.json --md out/assessment.md

offline-check:      ## everything that works without network access: validate + test + keyword eval
	$(MAKE) validate test eval-bm25

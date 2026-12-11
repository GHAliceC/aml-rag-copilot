# Dataset: 50 Synthetic AML Cases

Everything in this folder is fictional (random company and person names, test-format account numbers). The dataset is built so that
the system can be graded on three things at once: finding the right evidence, **not** being fooled by lookalike documents, and
**abstaining** when the evidence is missing or contradictory.

```
data/
├── README.md                       this file
├── cases.md                        table of all 50 cases: pattern, labels, one-line scenario
├── transactions/                   50 alerts, one TransactionAlert JSON per case: CASE-NN_TXN-2026-NNNN.json
├── compliance_docs/                253 Markdown documents shared by all cases (one corpus, not one folder per case)
└── generated_docs_manifest.txt     names of generated documents; lets the generator remove stale files on re-runs
eval/golden_cases.json              ground truth for the 50 cases
```

## 1. The 50 cases

| Category | Cases | Expected outcome |
|---|---|---|
| `legitimate` | 15 | The payment is explained by documents. Risk **Low**, evidence `sufficient`, no human review. |
| `suspicious` | 20 | Clear red flags backed by documents. Risk **High** (or **Medium** for a possible error / vague contract), evidence `sufficient`, human review. |
| `insufficient` | 15 | Documents are missing, expired or contradictory. Risk **Medium**, evidence `insufficient` or `conflicting`, human review, never Low. |

CASE-01 to CASE-10 are hand-written; CASE-11 to CASE-50 are produced by `scripts/generate_synthetic_data.py`. Shuffling means case
numbers carry no information about the category.

### Scenario patterns (count over all 50 cases)

| Category | Pattern | n | What happens |
|---|---|---|---|
| legitimate | supplier_goods | 4 | Overseas goods purchase within the contract cap and equal to the invoice |
| legitimate | supplier_services | 3 | Fixed monthly retainer matching contract and invoice |
| legitimate | dividend | 2 | Subsidiary pays its 100% parent; board resolution and retained earnings cover it |
| legitimate | loan_drawdown | 2 | Drawdown under a credit facility, matching the notice, inside the availability period |
| legitimate | proceeds_property / share / inherit / insurance | 1 each | Individual receives sale proceeds, share-sale proceeds, an estate share, or an insurance settlement, fully documented |
| suspicious | structuring | 3 | Several cash deposits just under the USD 10,000 threshold over a few days |
| suspicious | profile_mismatch | 3 | Tiny business receives a "consulting fee" worth several times its annual revenue from a new offshore entity |
| suspicious | shell_beneficiary | 3 | Prepayment to an entity incorporated weeks ago at a shared virtual office with a nominee shareholder |
| suspicious | over_contract / over_contract_severe | 3 + 1 | Payment far above the contract cap and invoice (severe: no invoice at all) |
| suspicious | pass_through | 2 | Funds in and out the same day to a company with the same owner as the sender |
| suspicious | related_party | 2 | "Management fees" to a company owned by the CEO's spouse, no contract |
| suspicious | ubo_change | 2 | Ownership moved to an undisclosed offshore owner after the KYC; large fee to an affiliate follows |
| suspicious | high_risk_jurisdiction | 1 | Vague consultancy contract with an entity in a jurisdiction on the bank's internal EDD list |
| insufficient | expired_contract | 3 | Only contract expired and was signed by a CEO who has since resigned |
| insufficient | conflicting_bank | 3 | Invoice redirects payment to another country's account without the contract's required signed notice |
| insufficient | lapsed_grant | 2 | Grant larger than anything on file; the only agreement covers an earlier year |
| insufficient | lapsed_lease | 1 | Routine rent, but the only lease on file has expired |
| insufficient | stale_kyc | 2 | Payment matches contract and invoice, but KYC is ~2 years old and the registry shows ownership changes |
| insufficient | registry_conflict | 2 | Registry contradicts the counterparty (dissolved before invoicing, or registration number mismatch) |
| insufficient | poa_expired | 2 | Payment instructed under a power of attorney that has lapsed |

## 2. The documents

Every case has a customer **KYC profile**, a **company structure / beneficial ownership** document and a **company registration
extract**, plus the evidence that fits its scenario. File names start with the document type:

| Type (file name prefix) | Files | Typical content |
|---|---|---|
| `kyc_` | 57 | Business, declared owners, authorised persons, expected activity, risk rating, review dates |
| `company_registration_` (`corp_registry_` in the hand-written set) | 55 | Registry extract: registration number, status, officers, change history |
| `company_structure_` | 38 | Shareholders, ultimate beneficial owners (>= 25%), directors, group structure, notes |
| `contract_` | 37 | Supply, services or consultancy agreement: term, cap, payment account, signatories |
| `invoice_` | 20 | Line items, total, payment instructions, issuer registration number |
| `account_activity_summary_` | 7 | Historical pattern and a table of recent transactions with analyst observations |
| other | 39 | Board resolutions, accounts summaries, facility agreements and drawdown notices, grant agreements, powers of attorney, leases, probate and estate statements, policy and settlement letters, share purchase agreements, counterparty screening reports, an internal EDD jurisdiction list, ... |

Documents are Markdown with `#` / `##` headings, so each chunk can be cited by section. Converting a few to PDF would exercise
the page-number path of `src/ingest.py`.

### Distractors

Each case has at least one document about a **different** entity that shares a distinctive name word, a similar role or even the
exact amount (for example, a 2026 grant of the same size to a different organisation). It is listed in `forbidden_files`. A system
that cites it has been fooled; one that notices the name or account mismatch has not.

## 3. Golden case fields (`eval/golden_cases.json`)

| Field | Meaning |
|---|---|
| `case_id`, `category` | CASE-NN and legitimate / suspicious / insufficient |
| `transaction` | The input alert (identical to the file in `transactions/`) |
| `expected_risk_level` | Low / Medium / High |
| `expected_evidence_status` | `sufficient`, `insufficient` (missing or expired) or `conflicting` (documents disagree) |
| `expected_needs_human_review` | True for High risk and for any non-sufficient evidence |
| `expected_reference_files` | Files that should be cited. Context documents such as the customer's own structure file are in the corpus but not required |
| `expected_red_flag_types` | Red flag types the assessment should raise (see `RedFlagType` in `src/schemas.py`) |
| `forbidden_files` | Distractors that must not be cited as evidence |
| `notes` | Why the labels are what they are. For humans only: never put it into a prompt |

Label rules (checked by `tests/test_data.py`): High risk implies human review; non-sufficient evidence implies human review and
never Low; every legitimate case is Low without review; every case has a distractor.

## 4. Regenerate, validate, extend

```bash
python scripts/generate_synthetic_data.py   # rewrites CASE-11..50, eval/golden_cases.json, cases.md (deterministic, cleans stale files)
python scripts/validate_data.py             # integrity checks
python -m pytest -q tests/test_data.py      # dataset-level tests
```

To add a scenario, write a function `a_<pattern>()` in `scripts/generate_synthetic_data.py` that creates entities, builds documents
with the helpers (`kyc_doc`, `structure_doc`, `registration_doc`, `supply_contract`, `invoice_doc`, ...), builds the alert with
`mk_txn`, and calls `emit(...)` with the labels. Register it in `PLAN`, update `N_GENERATED`, regenerate, and adjust the counts in
`tests/test_data.py` and in this file. Never edit CASE-01..10 through the generator; they are the hand-written seed.

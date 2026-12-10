"""Validate all synthetic data against src/schemas.py (run from the repo root).

    python scripts/validate_data.py

Checks:
  1. every file in data/transactions parses as a TransactionAlert, and transaction ids are unique;
  2. every eval/golden_cases*.json parses as a GoldenCaseSet;
  3. every file named in a golden case exists in data/compliance_docs, and no file is both
     "expected" and "forbidden" in the same case;
  4. every transaction file matches the transaction embedded in exactly one golden case.
Documents that no golden case names are reported as an FYI (supporting documents such as company
structure or registration extracts are allowed to be unlabelled).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.schemas import GoldenCaseSet, TransactionAlert  # noqa: E402

docs = {p.name for p in (ROOT / "data" / "compliance_docs").iterdir() if p.is_file()}
errors: list[str] = []

# 1) transactions
txn_files: dict[str, TransactionAlert] = {}
for f in sorted((ROOT / "data" / "transactions").glob("*.json")):
    alert = TransactionAlert.model_validate_json(f.read_text(encoding="utf-8"))
    if alert.transaction_id in txn_files:
        errors.append(f"duplicate transaction_id {alert.transaction_id} in {f.name}")
    txn_files[alert.transaction_id] = alert
print(f"OK  {len(txn_files)} transaction files")

# 2) + 3) golden cases
seen_ids: dict[str, str] = {}
used_docs: set[str] = set()
n_cases = 0
for gf in sorted((ROOT / "eval").glob("golden_cases*.json")):
    gs = GoldenCaseSet.model_validate_json(gf.read_text(encoding="utf-8"))
    n_cases += len(gs.cases)
    for c in gs.cases:
        if c.case_id in seen_ids:
            errors.append(f"duplicate case_id {c.case_id} in {gf.name} and {seen_ids[c.case_id]}")
        seen_ids[c.case_id] = gf.name
        for name in c.expected_reference_files + c.forbidden_files:
            used_docs.add(name)
            if name not in docs:
                errors.append(f"{c.case_id}: referenced file not found: {name}")
        both = set(c.expected_reference_files) & set(c.forbidden_files)
        if both:
            errors.append(f"{c.case_id}: files both expected and forbidden: {sorted(both)}")
        # 4) transaction file must match the golden case's embedded transaction
        tid = c.transaction.transaction_id
        if tid not in txn_files:
            errors.append(f"{c.case_id}: no transaction file for {tid}")
        elif txn_files[tid].model_dump_json() != c.transaction.model_dump_json():
            errors.append(f"{c.case_id}: transaction file differs from the golden case ({tid})")
    print(f"OK  {gf.name}: {len(gs.cases)} golden cases")

golden_tids = {c.transaction.transaction_id for gf in (ROOT / "eval").glob("golden_cases*.json")
               for c in GoldenCaseSet.model_validate_json(gf.read_text(encoding="utf-8")).cases}
for tid in sorted(set(txn_files) - golden_tids):
    errors.append(f"transaction {tid} has no golden case")

if errors:
    print("\n".join(errors))
    sys.exit(1)
print(f"\nAll good: {len(txn_files)} transactions, {n_cases} golden cases, {len(docs)} documents "
      f"({len(docs - used_docs)} supporting documents not named in any golden case).")

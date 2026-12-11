"""Data integrity tests for the 50-case dataset (run with: pytest -q)."""

import json
from collections import Counter
from pathlib import Path

from src.schemas import GoldenCaseSet, TransactionAlert

ROOT = Path(__file__).resolve().parent.parent
DOCS = {p.name for p in (ROOT / "data" / "compliance_docs").iterdir()}
GOLDEN = GoldenCaseSet.model_validate_json((ROOT / "eval" / "golden_cases.json").read_text(encoding="utf-8"))


def test_there_are_exactly_50_cases_with_sequential_ids():
    assert [c.case_id for c in GOLDEN.cases] == [f"CASE-{i:02d}" for i in range(1, 51)]


def test_class_balance_is_15_legitimate_20_suspicious_15_insufficient():
    counts = Counter(c.category.value for c in GOLDEN.cases)
    assert counts == {"legitimate": 15, "suspicious": 20, "insufficient": 15}


def test_every_case_has_a_distractor_and_at_least_one_expected_document():
    for c in GOLDEN.cases:
        assert c.expected_reference_files, c.case_id
        assert c.forbidden_files, f"{c.case_id} has no distractor document"


def test_all_referenced_documents_exist_and_are_never_both_expected_and_forbidden():
    for c in GOLDEN.cases:
        for name in c.expected_reference_files + c.forbidden_files:
            assert name in DOCS, f"{c.case_id}: {name} is missing"
        assert not set(c.expected_reference_files) & set(c.forbidden_files)


def test_one_transaction_file_per_case_and_it_matches_the_golden_case():
    files = sorted((ROOT / "data" / "transactions").glob("*.json"))
    assert len(files) == 50
    by_case = {f.name.split("_")[0]: TransactionAlert.model_validate_json(f.read_text(encoding="utf-8")) for f in files}
    for c in GOLDEN.cases:
        assert by_case[c.case_id].model_dump_json() == c.transaction.model_dump_json(), c.case_id


def test_labels_follow_the_decision_rules_of_the_schema():
    for c in GOLDEN.cases:
        if c.expected_risk_level.value == "High":
            assert c.expected_needs_human_review, c.case_id
        if c.expected_evidence_status.value != "sufficient":
            assert c.expected_needs_human_review and c.expected_risk_level.value != "Low", c.case_id
        if c.category.value == "legitimate":
            assert c.expected_risk_level.value == "Low" and not c.expected_needs_human_review, c.case_id


def test_transaction_ids_are_unique():
    ids = [c.transaction.transaction_id for c in GOLDEN.cases]
    assert len(ids) == len(set(ids))

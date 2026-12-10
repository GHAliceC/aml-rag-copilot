"""
Data Contract -- frozen in Step 1 (v0.1)

This file is the single source of truth for the whole project:
- data/transactions/*.json       must be parseable by TransactionAlert
- eval/golden_cases.json         must be parseable by GoldenCaseSet
- generator.py output            must pass AMLAssessment validation
- app.py request/response        reuses the models in this file directly

Before changing any field, follow the "Schema Change Rules" in CLAUDE.md.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "0.1.0"


class _Base(BaseModel):
    """Base class for all models: forbids extra fields so undefined keys from the LLM are rejected."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #
class RiskLevel(str, Enum):
    """Overall risk rating of an alert. High always requires human review (enforced in AMLAssessment)."""
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class EvidenceStatus(str, Enum):
    """Evidence sufficiency -- orthogonal to risk_level; exists specifically to express "don't make things up"."""

    SUFFICIENT = "sufficient"      # Evidence is enough to support the conclusion
    INSUFFICIENT = "insufficient"  # Key documents are missing (e.g., no contract/invoice)
    CONFLICTING = "conflicting"    # Documents contradict each other, or only outdated/expired info exists


class EvidenceStance(str, Enum):
    """Direction in which a reference bears on the risk judgment."""

    SUPPORTS_RISK = "supports_risk"              # Corroborates suspicion
    SUPPORTS_LEGITIMACY = "supports_legitimacy"  # Corroborates that the transaction is legitimate
    CONTEXT = "context"                          # Background info / contradictory or outdated


class RedFlagType(str, Enum):
    """Common AML typologies; golden cases use these for structured comparison."""

    STRUCTURING = "structuring"                    # Splitting transfers to evade thresholds
    PROFILE_MISMATCH = "profile_mismatch"          # Transaction inconsistent with KYC-declared business
    NO_SUPPORTING_DOCS = "no_supporting_docs"      # No contract/invoice support
    AMOUNT_EXCEEDS_CONTRACT = "amount_exceeds_contract"  # Exceeds contractually agreed amount
    HIGH_RISK_JURISDICTION = "high_risk_jurisdiction"
    RAPID_MOVEMENT = "rapid_movement"              # Rapid in-and-out / pass-through account
    SHELL_COMPANY_INDICATOR = "shell_company_indicator"
    OUTDATED_INFORMATION = "outdated_information"  # Legal representative / limit / authorization expired
    COUNTERPARTY_MISMATCH = "counterparty_mismatch"
    OTHER = "other"


# --------------------------------------------------------------------------- #
# Input: transaction alert
# --------------------------------------------------------------------------- #
class Party(_Base):
    """One side of a transaction (originator or beneficiary)."""

    account_id: str = Field(..., description="Account number (synthetic, masked)")
    name: str = Field(..., description="Entity name (individual/corporate)")
    entity_type: str = Field("corporate", description="individual | corporate")
    country: str = Field(..., min_length=2, max_length=2, description="ISO-3166 alpha-2")
    customer_id: Optional[str] = Field(
        None, description="Internal customer ID; used to link KYC documents. May be empty for external counterparties"
    )


class TransactionAlert(_Base):
    """One flagged transaction: the INPUT of the whole pipeline (retrieval query, LLM prompt, golden-case input)."""
    transaction_id: str
    amount: Decimal = Field(..., gt=0)
    currency: str = Field(..., min_length=3, max_length=3, description="ISO-4217")
    timestamp: datetime
    originator: Party
    beneficiary: Party
    channel: str = Field(..., description="SWIFT | ACH | wire | cash_deposit | ...")
    narrative: str = Field("", description="Transaction memo / summary")
    alert_rule: Optional[str] = Field(None, description="Monitoring rule that triggered this alert")
    related_transaction_ids: list[str] = Field(
        default_factory=list, description="Related transactions (e.g., the same batch of structured transfers)"
    )


# --------------------------------------------------------------------------- #
# Retrieval intermediates (used by ingest / retrieve; not part of the final output)
# --------------------------------------------------------------------------- #
class DocumentChunk(_Base):
    """A contiguous piece of a compliance document: the unit that is indexed, retrieved and cited."""
    doc_id: str
    file_name: str
    chunk_id: str = Field(..., description="Globally unique; recommended format `{doc_id}#c{index}`")
    text: str
    page: Optional[int] = Field(None, ge=1, description="PDF page number (1-based)")
    section: Optional[str] = Field(None, description="Markdown heading path")
    char_start: Optional[int] = Field(None, ge=0)
    char_end: Optional[int] = Field(None, ge=0)


class RetrievedChunk(_Base):
    """A chunk plus the score it received at each retrieval stage (None = that stage did not run)."""
    chunk: DocumentChunk
    bm25_score: Optional[float] = None
    dense_score: Optional[float] = None
    fused_score: Optional[float] = None
    rerank_score: Optional[float] = None


# --------------------------------------------------------------------------- #
# Output: references and assessment
# --------------------------------------------------------------------------- #
class ReferenceItem(_Base):
    """One cited piece of evidence in the final assessment. `excerpt` must be a verbatim quote of the chunk."""
    doc_id: str
    file_name: str
    chunk_id: str
    page: Optional[int] = Field(None, ge=1)
    section: Optional[str] = None
    excerpt: str = Field(
        ...,
        min_length=1,
        max_length=800,
        description="Must be a verbatim excerpt; evaluate.py checks that it appears in the corresponding chunk",
    )
    relevance_reason: str = Field(
        ..., min_length=1, description="Why this passage supports (or contradicts) the current judgment"
    )
    stance: EvidenceStance = EvidenceStance.CONTEXT


class RedFlag(_Base):
    """A suspicious indicator typed by RedFlagType and backed by chunks that are listed in the assessment's references."""
    type: RedFlagType
    description: str = Field(..., min_length=1)
    reference_chunk_ids: list[str] = Field(
        default_factory=list,
        description="chunk_ids supporting this red flag; must appear in references",
    )


class AMLAssessment(_Base):
    """The OUTPUT contract, i.e. what the compliance reviewer sees. The validator encodes 'do not make things up' as hard rules."""
    schema_version: str = SCHEMA_VERSION
    transaction_id: str
    risk_level: RiskLevel
    suspicion_score: float = Field(..., ge=0.0, le=1.0)
    red_flags: list[RedFlag] = Field(default_factory=list)
    summary: str = Field(
        ...,
        min_length=1,
        max_length=1200,
        description="Concise conclusion for the compliance reviewer; may only state facts grounded in references",
    )
    references: list[ReferenceItem] = Field(default_factory=list)
    evidence_status: EvidenceStatus
    missing_evidence: list[str] = Field(
        default_factory=list,
        description='Explicitly list missing evidence, e.g. "Missing valid 2024 service contract"',
    )
    needs_human_review: bool
    review_reason: Optional[str] = None

    # ---- Business consistency checks: "don't make things up" encoded in the contract ---- #
    @model_validator(mode="after")
    def _check_consistency(self) -> "AMLAssessment":
        # 1) Insufficient / conflicting evidence => human review required, and must state what is missing
        """Cross-field business rules. A violation raises ValueError (pydantic wraps it into a ValidationError)."""
        if self.evidence_status != EvidenceStatus.SUFFICIENT:
            if not self.needs_human_review:
                raise ValueError("needs_human_review must be True when evidence_status is not sufficient")
            if not self.missing_evidence:
                raise ValueError("missing_evidence is required when evidence is insufficient or conflicting")

        # 2) A "sufficient" conclusion must have references
        if self.evidence_status == EvidenceStatus.SUFFICIENT and not self.references:
            raise ValueError("references must not be empty when evidence_status=sufficient")

        # 3) High risk requires human review
        if self.risk_level == RiskLevel.HIGH and not self.needs_human_review:
            raise ValueError("High risk requires needs_human_review=True")

        # 4) A reason is required whenever human review is requested
        if self.needs_human_review and not self.review_reason:
            raise ValueError("review_reason is required when needs_human_review=True")

        # 5) Chunks cited by a red flag must appear in references
        ref_ids = {r.chunk_id for r in self.references}
        for flag in self.red_flags:
            missing = set(flag.reference_chunk_ids) - ref_ids
            if missing:
                raise ValueError(f"red_flag cites chunks not present in references: {sorted(missing)}")

        return self


# --------------------------------------------------------------------------- #
# Evaluation: golden case structure (elements of eval/golden_cases.json)
# --------------------------------------------------------------------------- #
class CaseCategory(str, Enum):
    """Scenario family of a golden case (what the case is designed to test)."""
    LEGITIMATE = "legitimate"          # Business rationale well supported; false positive
    SUSPICIOUS = "suspicious"          # Clearly anomalous / lacking support
    INSUFFICIENT = "insufficient"      # Evidence insufficient or contradictory; should escalate to a human


class GoldenCase(_Base):
    """One test case: an input alert, the expected labels, and the documents that should / must not be cited."""
    case_id: str
    category: CaseCategory
    transaction: TransactionAlert
    expected_risk_level: RiskLevel
    expected_evidence_status: EvidenceStatus
    expected_needs_human_review: bool
    expected_reference_files: list[str] = Field(
        default_factory=list, description="File names that should be cited (used for retrieval recall)"
    )
    expected_red_flag_types: list[RedFlagType] = Field(default_factory=list)
    forbidden_files: list[str] = Field(
        default_factory=list, description="Distractor documents: must not be cited as evidence"
    )
    notes: str = ""


class GoldenCaseSet(_Base):
    """File format of eval/golden_cases.json."""
    schema_version: str = SCHEMA_VERSION
    cases: list[GoldenCase]

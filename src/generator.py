"""
Step 3b: structured AML assessment generation with grounding checks.

Pipeline:
    TransactionAlert -> retrieval (+ optional cross-encoder re-rank) -> prompt -> LLM (JSON)
        -> resolve + verify -> AMLAssessment      (retry with feedback, max 2 retries)
        -> degraded "needs human review" result   (if every attempt fails verification)

Anti-hallucination design (see CLAUDE.md, section 5):
  1. The LLM never writes file names, doc ids, pages or sections. It only returns a `chunk_id` and a verbatim
     `excerpt`; this module fills in everything else from the retrieved chunk, so locations cannot be invented.
  2. Every excerpt must be an exact (whitespace-normalised) substring of the chunk it cites.
  3. Every number of 4+ digits (amounts, years, identifiers) in the summary and red-flag descriptions must
     appear somewhere in the transaction or the retrieved context.
  4. Policy checks: non-"sufficient" evidence may not be rated Low; the Pydantic rules in schemas.py
     (human review for High risk, missing_evidence when evidence is lacking, ...) are enforced.
  5. A response that still fails after the retries is never passed through: it is salvaged (invalid references
     dropped, evidence downgraded, human review forced) or replaced by a minimal degraded result.

CLI:
    python -m src.generator --txn data/transactions/CASE-01_TXN-2026-0001.json --dry-run     # show the prompt only
    python -m src.generator --txn data/transactions/CASE-01_TXN-2026-0001.json               # needs ANTHROPIC_API_KEY
    python -m src.generator --txn ... --mode bm25 --no-rerank --format markdown --md out.md  # lightweight run
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Protocol

from src.ingest import DEFAULT_DOCS_DIR, DEFAULT_MAX_CHARS, build_chunks
from src.retrieve import (
    DEFAULT_ENTITY_WEIGHT,
    DEFAULT_MAX_PER_DOC,
    DEFAULT_MODEL,
    DEFAULT_POOL,
    DEFAULT_RERANKER,
    CrossEncoderReranker,
    HybridRetriever,
    retrieve_for_alert,
)
from src.schemas import (
    SCHEMA_VERSION,
    AMLAssessment,
    DocumentChunk,
    EvidenceStance,
    EvidenceStatus,
    RedFlagType,
    RetrievedChunk,
    RiskLevel,
    TransactionAlert,
)

logger = logging.getLogger(__name__)

DEFAULT_LLM_MODEL = "claude-sonnet-5-5"  # override with AML_LLM_MODEL or --llm-model
DEFAULT_CONTEXT_CHUNKS = 8
DEFAULT_MAX_RETRIES = 2


# --------------------------------------------------------------------------- #
# LLM backends
# --------------------------------------------------------------------------- #
class LLMClient(Protocol):
    """Anything with a `complete(system, user) -> str` method. Tests plug in a scripted fake instead of a real model."""
    def complete(self, system: str, user: str) -> str: ...


class AnthropicClient:
    """Thin wrapper around the Anthropic Messages API. Key comes from ANTHROPIC_API_KEY; never hard-code it."""

    def __init__(self, model: Optional[str] = None, max_tokens: int = 2500, temperature: float = 0.0) -> None:
        """Read the API key from the environment and pick the model (argument > $AML_LLM_MODEL > default)."""
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError("Generation needs the Anthropic SDK: pip install anthropic") from exc
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set (use --dry-run to inspect the prompt without calling a model)")
        self._client = anthropic.Anthropic()
        self.model = model or os.environ.get("AML_LLM_MODEL", DEFAULT_LLM_MODEL)
        self.max_tokens, self.temperature = max_tokens, temperature

    def complete(self, system: str, user: str) -> str:
        """Send one system + user turn and return the concatenated text blocks of the reply."""
        response = self._client.messages.create(
            model=self.model, max_tokens=self.max_tokens, temperature=self.temperature,
            system=system, messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in response.content if getattr(block, "type", "") == "text")


# --------------------------------------------------------------------------- #
# Prompt
# --------------------------------------------------------------------------- #
_RED_FLAG_TYPES = ", ".join(t.value for t in RedFlagType)

SYSTEM_PROMPT = f"""You are an assistant for anti-money-laundering (AML) compliance reviewers. You assess ONE flagged \
transaction using ONLY the documents provided in <context>. You support a human reviewer; you do not make the final decision.

GROUNDING RULES (strict)
1. Use only facts found in <transaction> and <context>. Never use outside knowledge about these companies or people.
2. Every claim must be backed by a reference. Cite by `chunk_id` exactly as shown in the context headers.
3. Each reference `excerpt` must be copied VERBATIM from the cited chunk: exact consecutive characters, no paraphrasing, \
no ellipses, no joining text from different places. Prefer the shortest passage that proves the point.
4. Never write file names, document ids, page numbers or section names. Only `chunk_id` is needed; the system adds the rest.
5. Every amount, date, name and identifier in `summary` and in red-flag descriptions must appear in the transaction or \
the context. Do not introduce numbers that appear nowhere. Simple comparisons ("above the stated cap") are fine.
6. Documents can be about a DIFFERENT entity with a similar name, or an older/expired arrangement. Check company names, \
registration numbers, account numbers, dates and validity periods before relying on a document. Do not cite a document \
about another entity as evidence about this one.

DECISION RULES
- evidence_status:
    "sufficient"   : the documents are enough to support your conclusion.
    "insufficient" : key documents are missing, expired, or do not cover this payment.
    "conflicting"  : documents contradict each other, or details (names, accounts, ids, signers) do not match.
- If evidence_status is "insufficient" or "conflicting": list what is missing or inconsistent in `missing_evidence`, set \
needs_human_review=true, and do NOT rate risk_level "Low". Do not guess; absence of support is not support.
- risk_level: "Low" = the payment is fully explained and consistent with the documents; "Medium" = uncertain, partly \
explained, or a moderate inconsistency; "High" = clear red flags supported by the documents.
- needs_human_review must be true for High risk and whenever evidence_status is not "sufficient". When true, give \
`review_reason`.
- red flag `type` must be one of: {_RED_FLAG_TYPES}. Each red flag lists the `reference_chunk_ids` that support it, and \
those chunk ids must also appear in `references`.
- `stance` of a reference: "supports_risk", "supports_legitimacy" or "context".
- suspicion_score is a number from 0.0 (no suspicion) to 1.0 (very suspicious), consistent with risk_level.

OUTPUT FORMAT
Return ONE JSON object and nothing else (no markdown fences, no commentary), with exactly these keys:
{{
  "risk_level": "Low | Medium | High",
  "suspicion_score": 0.0,
  "evidence_status": "sufficient | insufficient | conflicting",
  "summary": "2-6 sentences for the compliance reviewer",
  "red_flags": [{{"type": "<red flag type>", "description": "...", "reference_chunk_ids": ["<chunk_id>"]}}],
  "references": [{{"chunk_id": "<chunk_id>", "excerpt": "<verbatim text>", "relevance_reason": "why this passage matters", \
"stance": "supports_risk | supports_legitimacy | context"}}],
  "missing_evidence": ["..."],
  "needs_human_review": true,
  "review_reason": "..."
}}"""


def _where(chunk: DocumentChunk) -> str:
    """Location of a chunk as shown in the prompt: the PDF page, or the Markdown section path."""
    if chunk.page:
        return f"page {chunk.page}"
    return chunk.section or "-"


def build_user_prompt(alert: TransactionAlert, context: list[RetrievedChunk], feedback: Optional[list[str]] = None) -> str:
    """Transaction + numbered context chunks (+ verification feedback on a retry)."""
    txn = json.dumps(json.loads(alert.model_dump_json()), indent=2, ensure_ascii=False)
    blocks = [f"[chunk_id: {r.chunk.chunk_id} | file: {r.chunk.file_name} | location: {_where(r.chunk)}]\n{r.chunk.text}"
              for r in context]
    prompt = (f"<transaction>\n{txn}\n</transaction>\n\n<context>\n" + "\n\n".join(blocks) + "\n</context>\n\n"
              "Assess this transaction and return the JSON object.")
    if feedback:
        prompt += ("\n\nYour previous answer was REJECTED by automatic verification for these reasons:\n"
                   + "\n".join(f"- {f}" for f in feedback)
                   + "\nFix every point and return the complete corrected JSON object.")
    return prompt


# --------------------------------------------------------------------------- #
# Parsing and verification helpers
# --------------------------------------------------------------------------- #
def parse_json_object(text: str) -> dict:
    """Parse the model reply: tolerate code fences and stray text around the JSON object."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("reply contains no JSON object")
        value = json.loads(cleaned[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("reply JSON is not an object")
    return value


def _norm_ws(text: str) -> str:
    """Collapse every whitespace run so that excerpts still match when the source text was line-wrapped."""
    return " ".join(text.split())


_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numeric_tokens(text: str) -> set[str]:
    """Numbers with 4+ digits (amounts, years, identifiers), normalised: '148,000.00' -> '148000'."""
    out = set()
    for match in _NUM_RE.finditer(text):
        token = match.group().rstrip(",.").replace(",", "")
        if "." in token:
            token = token.rstrip("0").rstrip(".")
        if len(re.sub(r"\D", "", token)) >= 4:
            out.add(token)
    return out


def _enum_value(raw, enum_cls, field_name: str, violations: list[str]):
    """Case-insensitive enum lookup. Records a violation and returns None when the value is not a member."""
    for member in enum_cls:
        if str(raw).strip().lower() == member.value.lower():
            return member.value
    violations.append(f"{field_name} must be one of {[m.value for m in enum_cls]}, got {raw!r}")
    return None


def resolve_assessment(raw: dict, alert: TransactionAlert, context: dict[str, DocumentChunk]) -> tuple[dict, list[str]]:
    """
    Turn the model's raw JSON into an AMLAssessment payload and collect every verification problem.
    File names, doc ids, pages and sections are copied from the retrieved chunk, never from the model.
    """
    v: list[str] = []
    risk = _enum_value(raw.get("risk_level"), RiskLevel, "risk_level", v)
    evidence = _enum_value(raw.get("evidence_status"), EvidenceStatus, "evidence_status", v)
    score = raw.get("suspicion_score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0.0 <= float(score) <= 1.0:
        v.append(f"suspicion_score must be a number between 0 and 1, got {score!r}")
    summary = raw.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        v.append("summary must be a non-empty string")
    if not isinstance(raw.get("needs_human_review"), bool):
        v.append("needs_human_review must be true or false")

    # ---- references: chunk must exist, excerpt must be verbatim ----
    references, seen = [], set()
    for idx, ref in enumerate(raw.get("references") or []):
        if not isinstance(ref, dict):
            v.append(f"references[{idx}] is not an object")
            continue
        chunk = context.get(str(ref.get("chunk_id")))
        if chunk is None:
            v.append(f"references[{idx}]: chunk_id {ref.get('chunk_id')!r} is not in the provided context")
            continue
        excerpt = ref.get("excerpt")
        if not isinstance(excerpt, str) or not excerpt.strip():
            v.append(f"references[{idx}] ({chunk.chunk_id}): excerpt is empty")
            continue
        if _norm_ws(excerpt) not in _norm_ws(chunk.text):
            v.append(f"references[{idx}] ({chunk.chunk_id}): excerpt is not a verbatim substring of that chunk")
            continue
        if not str(ref.get("relevance_reason") or "").strip():
            v.append(f"references[{idx}] ({chunk.chunk_id}): relevance_reason is empty")
            continue
        stance = _enum_value(ref.get("stance", EvidenceStance.CONTEXT.value), EvidenceStance, f"references[{idx}].stance", v)
        key = (chunk.chunk_id, _norm_ws(excerpt))
        if key in seen or stance is None:
            continue
        seen.add(key)
        references.append(dict(doc_id=chunk.doc_id, file_name=chunk.file_name, chunk_id=chunk.chunk_id, page=chunk.page,
                               section=chunk.section, excerpt=excerpt.strip(), relevance_reason=str(ref["relevance_reason"]).strip(),
                               stance=stance))
    cited = {r["chunk_id"] for r in references}

    # ---- red flags ----
    red_flags = []
    for idx, flag in enumerate(raw.get("red_flags") or []):
        if not isinstance(flag, dict):
            v.append(f"red_flags[{idx}] is not an object")
            continue
        ftype = _enum_value(flag.get("type"), RedFlagType, f"red_flags[{idx}].type", v)
        desc = str(flag.get("description") or "").strip()
        ids = [str(x) for x in (flag.get("reference_chunk_ids") or [])]
        if not desc:
            v.append(f"red_flags[{idx}]: description is empty")
        for cid in ids:
            if cid not in cited:
                v.append(f"red_flags[{idx}] cites chunk_id {cid!r} that is not among the valid references")
        if ftype and desc:
            red_flags.append(dict(type=ftype, description=desc, reference_chunk_ids=ids))

    # ---- numeric grounding of the free text ----
    allowed = numeric_tokens(alert.model_dump_json()) | numeric_tokens(" ".join(c.text for c in context.values()))
    free_text = " ".join([summary if isinstance(summary, str) else ""] + [f["description"] for f in red_flags])
    ungrounded = sorted(numeric_tokens(free_text) - allowed)
    if ungrounded:
        v.append(f"summary/red flags contain numbers that appear in neither the transaction nor the context: {ungrounded}")

    # ---- policy ----
    if risk == RiskLevel.LOW.value and evidence and evidence != EvidenceStatus.SUFFICIENT.value:
        v.append("risk_level must not be Low when evidence_status is insufficient or conflicting")

    payload = dict(
        schema_version=SCHEMA_VERSION, transaction_id=alert.transaction_id, risk_level=risk, suspicion_score=score,
        red_flags=red_flags, summary=summary, references=references, evidence_status=evidence,
        missing_evidence=[str(x) for x in (raw.get("missing_evidence") or [])],
        needs_human_review=raw.get("needs_human_review"), review_reason=raw.get("review_reason") or None,
    )
    return payload, v


def _validate(payload: dict) -> tuple[Optional[AMLAssessment], list[str]]:
    """Run the schema's own consistency rules. pydantic's ValidationError is a ValueError subclass."""
    try:
        return AMLAssessment.model_validate(payload), []
    except ValueError as exc:
        return None, [f"schema: {line.strip()}" for line in str(exc).splitlines() if line.strip()][:6]


# --------------------------------------------------------------------------- #
# Degraded results (never pass an unverified answer through)
# --------------------------------------------------------------------------- #
def fallback_assessment(alert: TransactionAlert, reason: str) -> AMLAssessment:
    """Minimal result for when no usable model answer exists. Always requires human review."""
    return AMLAssessment.model_validate(dict(
        schema_version=SCHEMA_VERSION, transaction_id=alert.transaction_id, risk_level="Medium", suspicion_score=0.5,
        red_flags=[], references=[], evidence_status="insufficient", needs_human_review=True,
        summary=f"No automated assessment could be produced for transaction {alert.transaction_id}. A human review is required.",
        missing_evidence=[f"Automated assessment unavailable: {reason}"], review_reason=reason))


def salvage_assessment(payload: dict, violations: list[str], alert: TransactionAlert, attempts: int) -> AMLAssessment:
    """
    Last resort for an answer that kept failing verification: keep only verified references, downgrade the
    evidence status and force human review, so the output can never look more certain than it is.
    """
    reason = f"Automated output failed grounding checks after {attempts} attempts: " + "; ".join(violations)[:500]
    kept = {r["chunk_id"] for r in payload["references"]}
    payload = dict(payload)
    payload["evidence_status"] = payload["evidence_status"] if payload["evidence_status"] != "sufficient" else "insufficient"
    if payload["evidence_status"] == "sufficient" or payload.get("risk_level") in (None, "Low"):
        payload["risk_level"] = "Medium"
    payload["risk_level"] = payload["risk_level"] or "Medium"
    if not isinstance(payload.get("suspicion_score"), (int, float)) or isinstance(payload.get("suspicion_score"), bool) \
            or not 0.0 <= payload["suspicion_score"] <= 1.0:
        payload["suspicion_score"] = 0.5
    payload["summary"] = payload.get("summary") or f"Automated assessment for {alert.transaction_id} did not pass verification."
    payload["red_flags"] = [dict(f, reference_chunk_ids=[c for c in f["reference_chunk_ids"] if c in kept]) for f in payload["red_flags"]]
    payload["missing_evidence"] = list(payload.get("missing_evidence") or []) + [reason]
    payload["needs_human_review"], payload["review_reason"] = True, reason
    assessment, errors = _validate(payload)
    return assessment or fallback_assessment(alert, reason if not errors else reason + " | " + errors[0])


# --------------------------------------------------------------------------- #
# Generation loop
# --------------------------------------------------------------------------- #
@dataclass
class GenerationTrace:
    """Diagnostics of one generation: context used, number of attempts, rejection reasons per attempt, degraded flag."""
    context_chunk_ids: list[str] = field(default_factory=list)
    attempts: int = 0
    violations_by_attempt: list[list[str]] = field(default_factory=list)
    degraded: bool = False


@dataclass
class AssessmentResult:
    """The final (always schema-valid) assessment together with its trace."""
    assessment: AMLAssessment
    trace: GenerationTrace


def generate_assessment(alert: TransactionAlert, context: list[RetrievedChunk], llm: LLMClient,
                        max_retries: int = DEFAULT_MAX_RETRIES) -> AssessmentResult:
    """Call the LLM, verify, and retry with feedback up to `max_retries` times; degrade safely if it never passes."""
    by_id = {r.chunk.chunk_id: r.chunk for r in context}
    trace = GenerationTrace(context_chunk_ids=list(by_id))
    feedback: Optional[list[str]] = None
    last_payload: Optional[dict] = None

    for attempt in range(1, max_retries + 2):
        trace.attempts = attempt
        reply = llm.complete(SYSTEM_PROMPT, build_user_prompt(alert, context, feedback))
        try:
            raw = parse_json_object(reply)
        except ValueError as exc:
            problems, payload = [f"reply is not valid JSON: {exc}"], None
        else:
            payload, problems = resolve_assessment(raw, alert, by_id)
            if not problems:
                assessment, problems = _validate(payload)
                if assessment is not None:
                    trace.violations_by_attempt.append([])
                    return AssessmentResult(assessment, trace)
        trace.violations_by_attempt.append(problems)
        logger.warning("attempt %d/%d rejected: %s", attempt, max_retries + 1, problems)
        feedback, last_payload = problems, payload or last_payload

    trace.degraded = True
    all_problems = trace.violations_by_attempt[-1]
    if last_payload is None:
        return AssessmentResult(fallback_assessment(alert, "; ".join(all_problems)[:500]), trace)
    return AssessmentResult(salvage_assessment(last_payload, all_problems, alert, trace.attempts), trace)


def assess_alert(alert: TransactionAlert, retriever: HybridRetriever, llm: LLMClient, *,
                 reranker: Optional[CrossEncoderReranker] = None, top_k: int = DEFAULT_CONTEXT_CHUNKS, pool: int = DEFAULT_POOL,
                 entity_weight: float = DEFAULT_ENTITY_WEIGHT, max_per_doc: Optional[int] = DEFAULT_MAX_PER_DOC,
                 max_retries: int = DEFAULT_MAX_RETRIES) -> AssessmentResult:
    """End to end for one alert: retrieve (+ re-rank) -> generate -> verify."""
    context = retrieve_for_alert(retriever, alert, top_k=top_k, max_per_doc=max_per_doc, entity_weight=entity_weight,
                                 reranker=reranker, pool=pool)
    return generate_assessment(alert, context, llm, max_retries)


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def render_markdown(a: AMLAssessment, alert: Optional[TransactionAlert] = None) -> str:
    """Reviewer-friendly Markdown view of an assessment."""
    lines = [f"# AML Assessment: {a.transaction_id}", ""]
    if alert:
        lines += [f"**Transaction:** {alert.currency} {alert.amount:,} from {alert.originator.name} to {alert.beneficiary.name} "
                  f"({alert.channel}, {alert.timestamp.date()})", ""]
    lines += [f"| Risk level | Suspicion score | Evidence | Human review |", "|---|---|---|---|",
              f"| **{a.risk_level.value}** | {a.suspicion_score:.2f} | {a.evidence_status.value} | {'Yes' if a.needs_human_review else 'No'} |", "",
              "## Summary", a.summary, ""]
    if a.review_reason:
        lines += ["## Why human review", a.review_reason, ""]
    if a.red_flags:
        lines.append("## Red flags")
        lines += [f"- **{f.type.value}**: {f.description}" + (f" _(refs: {', '.join(f.reference_chunk_ids)})_" if f.reference_chunk_ids else "")
                  for f in a.red_flags]
        lines.append("")
    if a.missing_evidence:
        lines += ["## Missing or inconsistent evidence"] + [f"- {m}" for m in a.missing_evidence] + [""]
    lines.append("## References")
    if not a.references:
        lines.append("_None._")
    for i, r in enumerate(a.references, 1):
        where = f"page {r.page}" if r.page else (r.section or "-")
        lines += [f"{i}. **{r.file_name}** ({where}, `{r.chunk_id}`, {r.stance.value})",
                  f"   > {r.excerpt}", f"   - Why: {r.relevance_reason}"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    """CLI entry point: retrieve, then dry-run or generate, verify, and print / write the JSON and Markdown outputs."""
    parser = argparse.ArgumentParser(prog="python -m src.generator", description="Generate a grounded AML assessment for one transaction.")
    parser.add_argument("--txn", type=Path, required=True, help="path to a TransactionAlert JSON file")
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="embedding model for dense/hybrid retrieval")
    parser.add_argument("--no-rerank", action="store_true", help="skip the cross-encoder re-ranker")
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER)
    parser.add_argument("--top-k", type=int, default=DEFAULT_CONTEXT_CHUNKS, help="chunks given to the LLM")
    parser.add_argument("--pool", type=int, default=DEFAULT_POOL, help="candidates passed to the re-ranker")
    parser.add_argument("--entity-weight", type=float, default=DEFAULT_ENTITY_WEIGHT)
    parser.add_argument("--max-per-doc", type=int, default=DEFAULT_MAX_PER_DOC, help="0 disables the per-file cap")
    parser.add_argument("--llm-model", default=None, help=f"default: $AML_LLM_MODEL or {DEFAULT_LLM_MODEL}")
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument("--dry-run", action="store_true", help="print the prompt and exit without calling a model")
    parser.add_argument("--format", choices=["json", "markdown", "both"], default="both")
    parser.add_argument("--out", type=Path, help="write the assessment JSON here")
    parser.add_argument("--md", type=Path, help="write the Markdown report here")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")

    try:
        alert = TransactionAlert.model_validate_json(args.txn.read_text(encoding="utf-8"))
        retriever = HybridRetriever(build_chunks(args.docs_dir, args.max_chars), mode=args.mode, model_name=args.model)
        reranker = None if args.no_rerank else CrossEncoderReranker(args.reranker_model)
        max_per_doc = args.max_per_doc or None
        if args.dry_run:
            context = retrieve_for_alert(retriever, alert, top_k=args.top_k, max_per_doc=max_per_doc,
                                         entity_weight=args.entity_weight, reranker=reranker, pool=args.pool)
            print("=== SYSTEM PROMPT ===\n" + SYSTEM_PROMPT + "\n\n=== USER PROMPT ===\n" + build_user_prompt(alert, context))
            return 0
        result = assess_alert(alert, retriever, AnthropicClient(args.llm_model), reranker=reranker, top_k=args.top_k, pool=args.pool,
                              entity_weight=args.entity_weight, max_per_doc=max_per_doc, max_retries=args.max_retries)
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    payload = json.dumps(json.loads(result.assessment.model_dump_json()), indent=2, ensure_ascii=False)
    markdown = render_markdown(result.assessment, alert)
    if args.format in ("json", "both"):
        print(payload)
    if args.format in ("markdown", "both"):
        print("\n" + markdown if args.format == "both" else markdown)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
    if args.md:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(markdown, encoding="utf-8")
    if result.trace.degraded:
        print(f"warning: output was degraded after {result.trace.attempts} attempts (human review required)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

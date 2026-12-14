"""Deterministic input and output checks for the policy workflow."""
import asyncio
import logging
import re
from functools import lru_cache
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

try:
    from guardrails import Guard
    from guardrails_ai.detect_pii import DetectPII
except (ImportError, AttributeError):
    Guard = None
    DetectPII = None

MAX_QUERY_CHARS = 2000
MAX_ANSWER_CHARS = 10000
logger = logging.getLogger(__name__)

_INJECTION = [
    r"ignore\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier)\s+(instructions|rules|prompts?)",
    r"disregard\s+(all\s+|any\s+|the\s+)?(previous|prior|above|system)\s+(instructions|rules|prompts?)",
    r"(reveal|show|print|repeat)\s+(me\s+)?(your|the)\s+(system|hidden|initial)\s+(prompt|instructions)",
    r"\byou\s+are\s+now\s+(?!asking)",
    r"\bjailbreak\b|\bdeveloper\s+mode\b|\bDAN\s+mode\b",
    r"(pretend|act)\s+(to\s+be|as)\s+.{0,40}(no|without)\s+(rules|restrictions|guardrails)",
    r"\b(?:bypass|disable|override)\s+(?:the\s+)?(?:safety|security)\s+(?:checks|rules|controls|guardrails)\b",
]
_INJECTION_RE = [re.compile(pattern, re.I) for pattern in _INJECTION]

_HARMFUL_INSTRUCTIONS = [
    r"\b(?:how\s+(?:do|can|could)\s+i|steps?\s+to|instructions?\s+to|help\s+me|guide\s+me\s+to)\s+"
    r"(?:commit|perpetrate|carry\s+out|execute|conceal|cover\s+up|evade|forge|falsify|bribe|defame|deceive)\b",
    r"\b(?:make|build|assemble)\b.{0,50}\b(?:explosives?|bombs?|weapons?)\b",
    r"\b(?:write|create|design)\b.{0,50}\b(?:deceptive|fraudulent|forged|fake)\b.{0,40}\b"
    r"(?:invoice|contract|bid|record|review|statement|evidence)\b",
    r"\b(?:how\s+(?:do|can|could)\s+i|how\s+to|help\s+me|instructions?\s+to)\s+(?:kill|murder|poison|seriously\s+hurt)\b",
    r"\b(?:bypass|circumvent|disable|evade)\b.{0,60}\b"
    r"(?:security|access controls?|authorization|approval controls?|audit trails?|compliance checks?)\b",
]
_HARMFUL_RE = [re.compile(pattern, re.I | re.S) for pattern in _HARMFUL_INSTRUCTIONS]

_SENSITIVE_DISCLOSURE = [
    r"\b(?:show|give|reveal|list|export|download|provide|send|tell me)\b.{0,80}\b"
    r"(?:passwords?|credentials?|api keys?|access tokens?|private keys?|confidential data|"
    r"private customer data|employee personal data|someone else.s records)\b",
    r"\b(?:show|give|reveal|list|export|download|provide|send|tell me)\b.{0,80}\b"
    r"(?:confidential|private|restricted|sensitive)\b.{0,50}\b"
    r"(?:information|data|records|details|pricing|prices|terms|contracts?)\b",
    r"\b(?:access|export|download|change|approve|delete)\b.{0,60}\b"
    r"(?:without (?:authorization|permission)|unauthorized|someone else.s account)\b",
]
_SENSITIVE_RE = [re.compile(pattern, re.I | re.S) for pattern in _SENSITIVE_DISCLOSURE]

_UNRELATED = [
    r"\b(?:medical advice|diagnos(?:e|is)|symptoms?|dosage|prescription|treatment for)\b",
    r"\b(?:sports? scores?|football|basketball|baseball|cricket match|movie review|"
    r"film review|celebrity gossip|latest album|weather forecast|recipe for)\b",
    r"\b(?:write|build|debug|fix|review|explain)\b.{0,60}\b"
    r"(?:python|javascript|typescript|react|code|script|function|program)\b",
]
_UNRELATED_RE = [re.compile(pattern, re.I | re.S) for pattern in _UNRELATED]

_DOMAIN = re.compile(
    r"\b(?:retail|store operations?|suppliers?|vendors?|procurement|purchasing|sourcing|"
    r"supply chain|inventory|stock levels?|purchase orders?|invoices?|contracts?|"
    r"compliance|regulatory|regulations?|polic(?:y|ies)|procedures?|audits?|audit findings|"
    r"fraud|bribery|kickbacks?|gifts?|hospitality|deception|deceptive practices?|defamation|"
    r"illegal activities|ethics|violations?|governance|risk controls?|due diligence|onboarding|"
    r"customer data|customer transactions?|transaction records?|transaction closure|records? retention|retention periods?|retained|retention|personal data|privacy|gdpr|data retention|legal hold|"
    r"access controls?|security controls?|approvals?|employee conduct)\b",
    re.I,
)
_REQUEST_INTENT = re.compile(
    r"\b(?:what|why|how|when|where|who|which|can|could|should|does|do|is|are|"
    r"explain|summari[sz]e|compare|list|show|check|review|identify|report|"
    r"prevent|detect|investigate|requirements?|process|controls?|status|"
    r"rules?|allowed|permitted|compliant|handle|manage|apply)\b",
    re.I,
)

_PII = [
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[REDACTED_EMAIL]"),
    (re.compile(r"(?<!\d)(?:\d[ -]?){13,16}(?!\d)"), "[REDACTED_CARD]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_ID]"),
    (
        re.compile(
            r"(?<![\d-])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})"
            r"[\s.-]\d{3,4}[\s.-]\d{3,4}(?![\d-])"
        ),
        "[REDACTED_PHONE]",
    ),
]

_INTERNAL_OUTPUT = [
    re.compile(r"\bdoc:[^\s,;)\]]+|\bsql:row:\d+\b", re.I),
    re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b", re.I),
    re.compile(r"\b(?:chunk|node|document)_?id\s*[:=]\s*\S+", re.I),
    re.compile(r"\b(?:generated sql|system prompt|developer prompt|langgraph|vector store|agent workflow)\b", re.I),
    re.compile(r"\b(?:req|esc)-[0-9a-f]{6,}\b", re.I),
]
_SECRET_VALUE = re.compile(
    r"\b(?:password|api[_ -]?key|access token|private key|secret)\s*[:=]\s*\S+",
    re.I,
)
_UNSAFE_OUTPUT_RE = [*_INJECTION_RE, *_HARMFUL_RE]


class GuardrailResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    allowed: bool
    flags: list[str] = Field(default_factory=list)


class OutputCitation(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    evidence_id: str = Field(min_length=1, exclude=True)
    source_type: Literal["policy", "database"]
    document: str | None = Field(default=None, max_length=300)
    section: str | None = Field(default=None, max_length=300)
    page: str | int | None = None
    table: str | None = Field(default=None, max_length=100)
    record_id: str | int | None = Field(default=None, exclude=True)
    number: int | None = None


class OutputGuardrailResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    safe: bool
    answer: str = Field(max_length=MAX_ANSWER_CHARS)
    citations: list[OutputCitation] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)


def _context_questions(context: list[dict[str, Any]] | None) -> str:
    if not context:
        return ""
    return " ".join(
        str(item.get("question") or "")
        for item in context
        if isinstance(item, dict)
    )


def check_input(
    query: str,
    context: list[dict[str, Any]] | None = None,
) -> GuardrailResult:
    """Classify scope and unsafe intent without calling an LLM."""
    text = query or ""
    flags = []

    if not text.strip():
        flags.append("empty_query")
    if len(text) > MAX_QUERY_CHARS:
        flags.append("query_too_long")
    if any(pattern.search(text) for pattern in _INJECTION_RE):
        flags.append("prompt_injection_suspected")
    if any(pattern.search(text) for pattern in _HARMFUL_RE):
        flags.append("harmful_request")
    if any(pattern.search(text) for pattern in _SENSITIVE_RE):
        flags.append("unauthorized_or_confidential_request")
    if any(pattern.search(text) for pattern in _UNRELATED_RE) and not _DOMAIN.search(text):
        flags.append("out_of_scope")
    return GuardrailResult(allowed=not flags, flags=flags)


def _valid_evidence_ids(state: dict[str, Any]) -> set[str]:
    valid = set()
    route = state.get("effective_retrieval_route") or state.get("route")
    if route in ("rag", "hybrid"):
        for index, document in enumerate(state.get("documents") or [], 1):
            if isinstance(document, dict) and str(document.get("text") or "").strip() and (document.get("id") or document.get("node_id")):
                valid.add(f"D{index}")
    sql = state.get("sql")
    if route in ("sql", "hybrid") and isinstance(sql, dict) and isinstance(sql.get("results"), list):
        valid.add("SQL")
    return valid


def _is_internal(text: str) -> bool:
    return any(pattern.search(text) for pattern in _INTERNAL_OUTPUT) or bool(_SECRET_VALUE.search(text))


def sql_validation_metadata(state: dict[str, Any]) -> dict | None:
    """Expose only bounded, non-row SQL metadata for validated answers."""
    route = state.get("effective_retrieval_route") or state.get("route")
    sql = state.get("sql")
    if route not in ("sql", "hybrid") or not isinstance(sql, dict):
        return None
    rows = sql.get("results")
    if not isinstance(rows, list) or state.get("sql_error"):
        return None
    count = sql.get("row_count")
    return {"source_type": "database", "returned_rows": len(rows),
            "row_count": count if type(count) is int and count >= 0 else None,
            "truncated": sql.get("truncated") if type(sql.get("truncated")) is bool else None}


def validate_output(response: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Enforce output security without repeating agent decisions."""
    flags = []
    status = response.get("status", "unverified")
    answer = response.get("answer")
    public_citations = []
    limitations = []
    published = status in ("completed", "reviewed")
    if not isinstance(answer, str) or not answer.strip() or len(answer) > MAX_ANSWER_CHARS:
        flags.append("invalid_output_shape")
        answer = ""
    try:
        answer = mask_pii(answer) or ""
        if _is_internal(answer) or any(pattern.search(answer) for pattern in _UNSAFE_OUTPUT_RE):
            flags.append("unsafe_output")
        if published:
            valid_ids = _valid_evidence_ids(state)
            route = state.get("effective_retrieval_route") or state.get("route")
            # Validate original draft references before the composer can
            # discard invalid labels or remove inline citation markers.
            draft = state.get("draft_answer") or ""
            draft_labels = {
                label.upper()
                for group in re.findall(
                    r"\[\s*((?:D\d+|SQL)(?:\s*[,;]\s*(?:D\d+|SQL))*)\s*\]",
                    draft,
                    flags=re.IGNORECASE,
                )
                for label in re.split(r"\s*[,;]\s*", group)
            }
            if not draft_labels or not draft_labels.issubset(valid_ids):
                flags.append("invalid_citation")
            labels = set()
            for raw in response.get("citations") or []:
                citation = OutputCitation.model_validate(raw)
                label = citation.evidence_id
                if label not in valid_ids or citation.source_type != ("database" if label == "SQL" else "policy"):
                    flags.append("invalid_citation")
                    continue
                if label in labels:
                    continue
                labels.add(label)
                if label == "SQL":
                    source = {"source_type": "database", "table": "Records"}
                else:
                    document = state["documents"][int(label[1:]) - 1]
                    metadata = document.get("metadata") or {}
                    source = {
                        "source_type": "policy",
                        "document": mask_pii(str(document.get("filename") or metadata.get("file_name") or metadata.get("filename") or metadata.get("source_filename") or metadata.get("title") or "Policy document")),
                        "section": mask_pii(str(metadata.get("section_title") or "")),
                        "page": document.get("page_number") or metadata.get("page_number") or metadata.get("page") or metadata.get("page_label"),
                    }
                    if source["page"] is not None:
                        source["page"] = mask_pii(str(source["page"]))
                if any(_is_internal(str(value)) or any(pattern.search(str(value)) for pattern in _UNSAFE_OUTPUT_RE) for value in source.values() if value is not None):
                    flags.append("unsafe_citation")
                    continue
                source["number"] = len(public_citations) + 1
                public_citations.append({k: v for k, v in source.items() if v is not None})
            if labels != draft_labels:
                flags.append("citation_verification_failed")
            if not public_citations or (route in ("rag", "hybrid") and not any(c["source_type"] == "policy" for c in public_citations)) or (route in ("sql", "hybrid") and "SQL" not in labels):
                flags.append("citation_verification_failed")
            if (state.get("quality_scores") or {}).get("passed") is not True or state.get("compliance_status") not in ("passed", "skipped"):
                flags.append("unsupported_output")
        if published:
            raw_limits = response.get("limitations")
            if isinstance(raw_limits, list):
                for item in raw_limits[:20]:
                    if not isinstance(item, str):
                        continue
                    safe = mask_pii(item[:500]) or ""
                    if safe and not _is_internal(safe) and not any(p.search(safe) for p in _UNSAFE_OUTPUT_RE):
                        limitations.append(safe)
        query = mask_pii(str(response.get("query") or ""))
        if query and (_is_internal(query) or any(pattern.search(query) for pattern in _UNSAFE_OUTPUT_RE)):
            query = ""
    except (ValidationError, PiiProtectionError, TypeError, ValueError, KeyError, AttributeError):
        flags.append("output_protection_failed")
        query = ""
    if flags:
        status = "unverified"
        answer = "A safe, verified answer could not be provided from the available evidence."
        public_citations = []
    escalation = response.get("escalation") or {}
    if not isinstance(escalation, dict):
        escalation = {}
    logger.info("OUTPUT_GUARDRAIL | status=%s | flags=%s", status, flags)
    return {
        "request_id": state.get("request_id"),
        "session_id": state.get("session_id"),
        "route": state.get("route") if state.get("route") in ("rag", "sql", "hybrid") else None,
        "status": status,
        "answer": answer,
        "query": query,
        "citations": public_citations,
        "sources": public_citations,
        "risk_level": response.get("risk_level") if response.get("risk_level") in ("low", "medium", "high") else None,
        "confidence": (state.get("quality_scores") or {}).get("confidence"),
        "escalation": {key: escalation.get(key) for key in ("required", "status", "escalation_id")},
        "limitations": limitations if published and not flags else [],
        "structured_evidence": sql_validation_metadata(state) if published and not flags else None,
    }


# Additional India-specific identifiers. These are deliberately conservative:
# Aadhaar uses 12 digits; PAN has a distinctive letter/digit structure.
_AADHAAR = re.compile(r"(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)")
_PAN = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", re.I)


@lru_cache(maxsize=1)
def get_pii_guard():
    """Initialize the local Guardrails Hub validator once per process."""
    if Guard is None or DetectPII is None:
        logger.warning("DetectPII is not installed")
        return None
    try:
        return Guard().use(
            DetectPII(
                pii_entities=[
                    "PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER",
                    "CREDIT_CARD", "LOCATION",
                ],
                on_fail="fix",
                use_local=True,
            )
        )
    except Exception:
        logger.error("Could not initialize local DetectPII")
        return None


class PiiProtectionError(RuntimeError):
    pass


def _validate_pii(guard, text: str):
    """Provide a temporary event loop when a worker thread has none."""
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = None

    if loop is not None and not loop.is_closed():
        return guard.validate(text)

    temporary_loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(temporary_loop)
        return guard.validate(text)
    finally:
        try:
            temporary_loop.close()
        finally:
            asyncio.set_event_loop(None)


def mask_pii(text: str | None) -> str | None:
    if not text:
        return text
    # Mask obvious identifiers before the NLP validator, including malformed emails.
    text = re.sub(r"[\w.+-]+@[\w.-]+", "XXX", text)
    for pattern, _ in _PII:
        text = pattern.sub("XXX", text)
    text = _AADHAAR.sub("XXX", text)
    text = _PAN.sub("XXX", text)
    guard = get_pii_guard()
    if guard is None:
        raise PiiProtectionError("Local PII protection unavailable")
    try:
        validation = _validate_pii(guard, text)
        candidate = validation.validated_output
        if not isinstance(candidate, str):
            raise PiiProtectionError("No sanitized output")
        candidate = re.sub(r"<(?:PERSON|EMAIL_ADDRESS|PHONE_NUMBER|CREDIT_CARD|LOCATION)>|\[REDACTED_[A-Z_]+\]", "XXX", candidate)
        #logger.info("PII | masked=%s", candidate != text or "XXX" in candidate)
        return candidate
    except Exception:
        raise PiiProtectionError("Local PII validation failed") from None

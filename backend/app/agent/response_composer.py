"""Compose the final response using existing agent results.

No LLM calls, evidence evaluation, risk assessment,
compliance validation or human handoff decisions.
"""

import logging
import re


from app.graph.state import AgentState
from app.graph.sanitize import sanitize
from app.security.guardrails import mask_pii, sql_validation_metadata


logger = logging.getLogger(__name__)


CITATION_PATTERN = re.compile(
    r"\[\s*((?:D\d+|SQL)"
    r"(?:\s*[,;]\s*(?:D\d+|SQL))*)\s*\]",
    flags=re.IGNORECASE,
)


# --------------------------------------------------
# 1. Prepare sources from existing citations
# --------------------------------------------------

def build_citations(state: AgentState) -> list[dict]:

    answer = state.get("draft_answer") or ""

    documents = state.get("documents") or []

    sql = state.get("sql")

    labels = list(dict.fromkeys(
        label.upper()
        for group in CITATION_PATTERN.findall(answer)
        for label in re.split(r"\s*[,;]\s*", group)
    ))

    citations = []

    for label in labels:

        if label == "SQL":

            if isinstance(sql, dict):

                citations.append({
                    "source_type": "database",
                    "evidence_id": "SQL",
                    "table": "database",
                    "record_id": None,
                    "row_count": sql.get("row_count"),
                })

            continue

        index = int(label[1:]) - 1

        if not 0 <= index < len(documents):
            continue

        document = documents[index]

        metadata = document.get("metadata") or {}

        citations.append({

            "source_type": "policy",

            "evidence_id": label,

            "document_id": (
                document.get("id")
                or document.get("node_id")
            ),

            "document": (
                document.get("filename")
                or metadata.get("file_name")
                or metadata.get("filename")
                or metadata.get("source_filename")
                or metadata.get("title")
            ),

            "section": metadata.get("section_title"),

            "page": (
                document.get("page_number")
                or metadata.get("page_number")
                or metadata.get("page")
                or metadata.get("page_label")
            ),
        })

    return citations


# --------------------------------------------------
# 2. Format the existing answer
# --------------------------------------------------

def format_answer(answer: str) -> str:

    answer = CITATION_PATTERN.sub("", answer)

    answer = re.sub(r"\(\s*\)", "", answer)

    answer = re.sub(
        r"[ \t]+([.,;:!?])",
        r"\1",
        answer,
    )

    return answer.strip()


# --------------------------------------------------
# 3. Compose final response
# --------------------------------------------------

def compose_node(state: AgentState) -> dict:

    logger.info("RESPONSE | composition started")

    quality = state.get("quality_scores") or {}

    assessment = state.get("assessment") or {}

    risk = state.get("risk_assessment") or {}

    escalation = state.get("escalation") or {}

    decision = state.get("review_decision") or {}

    compliance_status = state.get("compliance_status")

    draft = state.get("draft_answer") or ""

    # Consume existing validation results.
    # Do not perform another evaluation.

    validated = (
        quality.get("passed") is True
        and compliance_status in ("passed", "skipped")
        and state.get("evidence_sufficient") is True
        and not any(state.get(k) for k in ("routing_error", "retrieval_error", "sql_error", "assessment_error"))
        and bool(draft.strip())
    )

    status = "unverified"

    answer = (
        "The available evidence could not be verified "
        "sufficiently to provide a reliable answer."
    )

    published = False

    # ----------------------------------------------
    # Recorded human review outcome, if available
    # ----------------------------------------------

    review_type = decision.get("decision")

    if state.get("blocked"):

        status = "blocked"

        answer = (
            "This request cannot be processed. "
            "Please submit an authorized retail "
            "policy or compliance question."
        )

    elif review_type == "rejected":

        status = "rejected"

        answer = (
            "The human reviewer rejected "
            "the proposed determination."
        )

    elif review_type == "needs_more_information":

        status = "awaiting_information"

        answer = (
            "The human reviewer requested "
            "additional information."
        )

    # ----------------------------------------------
    # Existing validated answer
    # ----------------------------------------------

    elif state.get("needs_human_review") and review_type not in ("approved", "edited"):
        status = "pending_human_review" if escalation.get("escalation_id") else "unverified"
        answer = "This request requires authorized human review."

    elif validated:

        # Publication safeguard only.
        # The Risk Agent and graph own handoff routing.

        review_resolved = (
            not state.get("needs_human_review")
            or review_type in ("approved", "edited")
        )

        if review_resolved:

            answer = format_answer(draft)

            status = (
                "reviewed"
                if review_type in ("approved", "edited")
                else "completed"
            )

            published = True

    # ----------------------------------------------
    # Attach existing evidence references
    # ----------------------------------------------

    citations = (
        build_citations(state)
        if published
        else []
    )

    sources = [
        {
            "number": index,
            **citation,
        }
        for index, citation in enumerate(
            citations,
            start=1,
        )
    ]

    # ----------------------------------------------
    # Prepare final API response
    # ----------------------------------------------

    response = {

        "request_id": state.get("request_id"),

        "session_id": state.get("session_id"),

        "query": mask_pii(
            state.get("query") or ""
        ),

        "status": status,

        "answer": mask_pii(answer),

        "route": state.get("route"),

        "risk_level": (
            risk.get("risk_level")
            or state.get("preliminary_risk")
        ),

        "confidence": quality.get("confidence"),

        "quality_scores": quality,

        "citations": citations,

        "sources": sources,

        "structured_evidence": sql_validation_metadata(state) if published else None,

        "validation": {

            "evidence_status": (
                "sufficient"
                if validated
                else "insufficient"
            ),

            "compliance_status": compliance_status,

            "policy_validation": assessment.get(
                "policy_validation"
            ),

            "findings": (
                assessment.get("findings") or []
                if published
                else []
            ),
        },

        "risk": {

            "preliminary": state.get(
                "preliminary_risk"
            ),

            "rationale": (
                risk.get("rationale")
                if published
                else None
            ),

            "triggers": (
                risk.get("triggers") or []
                if published
                else []
            ),
        },

        "escalation": {

            "required": state.get(
                "needs_human_review", False
            ),

            "status": escalation.get("status"),

            "escalation_id": escalation.get(
                "escalation_id"
            ),
        },

        "retry_count": state.get("retry_count", 0),

        "limitations": assessment.get("missing_information") or [],

        "guardrail_flags": state.get(
            "guardrail_flags", []
        ),

        "trace": [],
    }

    logger.info(
        "RESPONSE | status=%s",
        status,
    )

    return {

        "final_response": sanitize(response),

        "task_completed": published,

        "task_failed": status == "unverified",
    }
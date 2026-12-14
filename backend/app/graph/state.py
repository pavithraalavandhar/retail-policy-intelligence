"""Shared LangGraph state.
Intent executes once; rejected input goes to response.
Initial retrieval with passed quality, sufficient evidence and low risk
without mandatory review may go directly to response.
Otherwise compliance validates; mandatory review goes to escalation.
Accepted compliance goes to risk; failed compliance permits one reflection.
Successful reflection returns to retrieval, then compliance, then risk
(unless mandatory escalation applies). Failed reflection goes to risk.
Risk review required goes to escalation and human review; otherwise response.
Every agent returns a partial state update.
"""

import operator

from typing import Annotated, Any, Literal, TypedDict


class AgentState(TypedDict, total=False):

    # ==========================================
    # 1. REQUEST CONTEXT
    # ==========================================

    request_id: str
    session_id: str
    user_id: str
    user_roles: list[str]

    # Initially contains the sanitized user question.
    # Updated by the Intent Agent after context resolution.

    query: str

    history: list[dict[str, Any]]

    top_k: int

    # ==========================================
    # 2. INTENT AND EXECUTION PLAN
    # ==========================================

    # Semantic input validation result.
    # Only allowed requests proceed to retrieval.

    input_status: Literal[
        "allowed",
        "out_of_scope",
        "prompt_injection_suspected",
        "harmful_request",
        "unauthorized_or_confidential_request",
        "clarification_required",
        "unsupported_lookup",
    ]

    current_plan: dict[str, Any]

    route: Literal["rag", "sql", "hybrid"]

    routing_reason: str

    routing_error: str | None

    preliminary_risk: Literal["low", "medium", "high"]

    # ==========================================
    # 3. RETRIEVAL AND GROUNDED ANSWER
    # ==========================================

    documents: list[dict[str, Any]]

    sql: dict[str, Any] | None

    sql_error: str | None

    retrieval_error: str | None

    candidate_document_count: int

    effective_retrieval_route: Literal[
        "rag",
        "sql",
        "hybrid",
    ]

    draft_answer: str

    # ==========================================
    # 4. EVIDENCE QUALITY AND THRESHOLD
    # ==========================================

    # Independent LLM-based evidence and answer
    # evaluation.
    #
    # quality_scores["passed"] controls threshold
    # routing.

    quality_scores: dict[str, Any]

    quality_review_reasons: list[str]

    evidence_sufficient: bool

    assessment_error: str | None

    # ==========================================
    # 5. COMPLIANCE VALIDATION
    # ==========================================

    # Stores compliance findings, validation reasons
    # and policy-mandated review requirements.
    #
    # Reuses existing evidence quality results.

    assessment: dict[str, Any]

    compliance_status: Literal[
        "pending",
        "skipped",
        "passed",
        "failed",
    ]

    # ==========================================
    # 6. REFLECTION AND REPLANNING
    # ==========================================

    # Analysis of the current execution plan,
    # failure reasons and proposed improvements.

    reflection_analysis: str

    # 0 = Initial attempt.
    # 1 = Single retry used.

    retry_count: int

    # ==========================================
    # 7. RISK ASSESSMENT
    # ==========================================

    # Executed after accepted compliance or exhausted/failed replanning.

    risk_assessment: dict[str, Any]

    # Single source of truth for human handoff.
    # Determined by Risk Agent or mandatory compliance escalation.

    needs_human_review: bool

    review_reasons: list[str]

    # ==========================================
    # 8. HUMAN HANDOFF
    # ==========================================

    escalation: dict[str, Any]

    review_decision: dict[str, Any]

    # ==========================================
    # 9. RESPONSE COMPOSER
    # ==========================================

    # Handles validated answers, rejected inputs,
    # insufficient evidence, human review and
    # technical errors.

    final_response: dict[str, Any]

    # ==========================================
    # 10. EXECUTION STATUS
    # ==========================================

    task_completed: bool

    task_failed: bool

    error_message: str | None

    # ==========================================
    # 11. HISTORY AND OBSERVABILITY
    # ==========================================

    # Preserves original and revised execution
    # plans across retrieval attempts.

    plan_history: Annotated[
        list[dict[str, Any]],
        operator.add,
    ]

    # Historical errors for audit and debugging.
    # Previous errors do not necessarily mean
    # the current retrieval attempt has failed.

    node_errors: Annotated[
        list[dict[str, str]],
        operator.add,
    ]

    trace: list[dict[str, Any]]
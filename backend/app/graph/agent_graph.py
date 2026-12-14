"""Query graph with bounded reflection and persistent human review.

Intent classification executes once.

Retrieval generates a grounded answer and evaluates quality.

Compliance validates business policy application.

Reflection analyzes failures and revises the retrieval plan.

Compliance-accepted requests and exhausted recovery paths reach the Risk Agent.

Initial mandatory compliance review escalates directly; after a retry the Risk Agent decides.

A maximum of one retrieval retry is permitted.
"""

import logging
import os
import uuid

from threading import Lock

from langgraph.graph import START, END, StateGraph
from langgraph.types import Command

from app.graph.state import AgentState

from app.agent.intent_agent import intent_node
from app.agent.retrieval_agent import retrieval_node
from app.agent.compliance_agent import compliance_node
from app.agent.reflection_agent import reflection_node
from app.agent.risk_agent import risk_node

from app.agent.escalation_agent import (
    escalation_manager_node,
    human_review_node,
)

from app.agent.response_composer import compose_node

from app.evaluation.quality import (
    evaluate_quality,
    evidence_text,
)

from app.security.guardrails import (
    validate_output,
    mask_pii,
)

from app.graph.sanitize import sanitize
from app.logging_setup import request_context

from app.observability import (
    traced,
    request_id as trace_request_id,
    query_trace,
    trace_result,
    record_scores,
)


logger = logging.getLogger(__name__)


# --------------------------------------------------
# 1. Intent routing
# --------------------------------------------------

def after_intent(state: AgentState) -> str:

    if state.get("routing_error"):

        return "compose"

    if state.get("input_status") != "allowed":
        return "compose"

    plan = state.get("current_plan") or {}

    if plan.get("route") not in (
        "rag",
        "sql",
        "hybrid",
    ):

        return "compose"

    return "retrieval"


# --------------------------------------------------
# 2. Retrieval and quality routing
# --------------------------------------------------

def after_retrieval(state: AgentState) -> str:
    if state.get("retry_count", 0) >= 1:
        return "compliance"
    quality = state.get("quality_scores") or {}
    assessment = state.get("assessment") or {}
    if (quality.get("passed") is True
        and state.get("evidence_sufficient") is True
        and state.get("preliminary_risk") == "low"
        and not assessment.get("mandatory_human_review")
        and not any(state.get(k) for k in ("routing_error", "retrieval_error", "sql_error", "assessment_error"))):
        return "compose"
    return "compliance"


# --------------------------------------------------
# 3. Compliance routing
# --------------------------------------------------

def after_compliance(state: AgentState) -> str:
    if state.get("retry_count", 0) >= 1:
        return "risk"
    if (state.get("assessment") or {}).get("mandatory_human_review") is True:
        return "escalation"
    if state.get("compliance_status") == "passed" and (state.get("quality_scores") or {}).get("passed") is True:
        return "risk"
    if state.get("retry_count", 0) < 1:
        return "reflection"
    return "risk"


# --------------------------------------------------
# 4. Reflection and replanning
# --------------------------------------------------

def reflect(state: AgentState) -> dict:

    update = reflection_node(state)

    # Reflection Agent already performs:
    #
    # - Failure analysis
    # - Revised plan generation
    # - Plan validation
    # - Plan comparison
    # - Retry count increment
    #
    # The graph only prepares state for execution.

    retry_accepted = (

        state.get("retry_count", 0) == 0

        and update.get("retry_count") == 1

        and update.get("compliance_status")
        == "pending"

        and bool(update.get("current_plan"))
    )

    if not retry_accepted:

        logger.warning(
            "GRAPH | no accepted retrieval retry"
        )

        return {

            **update,

            "compliance_status": "failed",
        }

    # Preserve an applicable mandatory review
    # requirement identified during compliance.

    previous_assessment = (
        state.get("assessment") or {}
    )

    retained_assessment = {}

    if previous_assessment.get(
        "mandatory_human_review"
    ):

        retained_assessment = {

            "mandatory_human_review": True,

            "review_reason": previous_assessment.get(
                "review_reason", ""
            ),
        }

    logger.info(
        "GRAPH | accepted revised plan | retry=%s",
        update["retry_count"],
    )

    # Clear previous attempt results before
    # executing the revised retrieval plan.

    return {

        **update,

        "documents": [],

        "sql": None,

        "sql_error": None,

        "retrieval_error": None,

        "assessment_error": None,

        "candidate_document_count": 0,

        "effective_retrieval_route":
            update["current_plan"]["route"],

        "draft_answer": "",

        "quality_scores": {},

        "quality_review_reasons": [],

        "evidence_sufficient": False,

        "assessment": retained_assessment,

        "risk_assessment": {},

        "needs_human_review": False,

        "review_reasons": [],
    }


def after_reflection(state: AgentState) -> str:

    if (

        state.get("retry_count") == 1

        and state.get("compliance_status")
        == "pending"
    ):

        return "retrieval"

    return "risk"


# --------------------------------------------------
# 5. Compliance execution
#
# Preserve applicable mandatory review findings
# across the bounded retrieval retry.
# --------------------------------------------------

def compliance(state: AgentState) -> dict:

    previous_assessment = (
        state.get("assessment") or {}
    )

    update = compliance_node(state)

    if previous_assessment.get(
        "mandatory_human_review"
    ):

        assessment = dict(
            update.get("assessment") or {}
        )

        assessment["mandatory_human_review"] = True

        reasons = [

            previous_assessment.get("review_reason"),

            assessment.get("review_reason"),
        ]

        assessment["review_reason"] = "; ".join(

            dict.fromkeys(
                reason for reason in reasons if reason
            )
        )

        update["assessment"] = assessment

        update["preliminary_risk"] = "high"

    if (update.get("assessment") or {}).get("mandatory_human_review") is True:
        reason = update["assessment"].get("review_reason") or "Mandatory policy review"
        update.update(needs_human_review=True, review_reasons=[reason],
                      risk_assessment={"risk_level": "high", "rationale": reason, "triggers": [reason]})
    return update


# --------------------------------------------------
# 6. Final risk routing
# --------------------------------------------------

def after_risk(state: AgentState) -> str:

    if state.get("needs_human_review") is not False:

        return "escalation"

    return "compose"


# --------------------------------------------------
# 7. Human review
# --------------------------------------------------

def review(state: AgentState) -> dict:

    update = human_review_node(state)

    decision = update.get("review_decision") or {}

    # Approved or rejected decisions are handled
    # by the Response Composer.

    if decision.get("decision") != "edited":

        return update

    # A human-edited answer is a new answer.
    #
    # Quality scores belonging to the original
    # answer must not be reused.

    logger.info(
        "REVIEW | validating edited answer"
    )

    try:
        answer = (mask_pii(sanitize(
            decision.get("edited_answer") or ""
        )) or "").strip()

        evidence = mask_pii(

            evidence_text(

                state.get("documents") or [],

                state.get("sql"),
            )
        )

        quality = evaluate_quality(

            question=mask_pii(state["query"]),

            answer=answer,

            evidence=evidence,
        )

        quality_passed = (

            bool(answer)

            and quality.get("passed") is True
        )

        reasons = list(
            quality.get("failure_reasons") or []
        )

        if not quality_passed and not reasons:

            reasons.append(
                "Edited answer failed quality validation"
            )

        validation_state = {

            **state,

            **update,

            "draft_answer": answer,

            "quality_scores": quality,

            "quality_review_reasons": reasons,

            "evidence_sufficient": quality_passed,

            "assessment_error": None,
        }

        # Do not accept an edited answer when
        # its independent quality check fails.

        if not quality_passed:

            logger.warning(
                "REVIEW | edited answer failed quality"
            )

            return {

                **update,

                "draft_answer": "",

                "quality_scores": quality,

                "quality_review_reasons": reasons,

                "evidence_sufficient": False,

                "assessment": {},

                "compliance_status": "failed",
            }

        # Validate business policy application
        # using the freshly evaluated answer.

        checked = compliance_node(

            validation_state,

            exact_review=True,
        )

        valid = (

            checked.get("compliance_status")
            == "passed"

            and not checked.get("assessment_error")
        )

        if not valid:

            logger.warning(
                "REVIEW | edited answer failed compliance"
            )

        else:

            logger.info(
                "REVIEW | edited answer validated"
            )

        return {

            **update,

            **checked,

            "draft_answer": answer if valid else "",

            "quality_scores": quality,

            "quality_review_reasons": reasons,

            "evidence_sufficient": quality_passed,

            "compliance_status": (
                "passed" if valid else "failed"
            ),
        }

    except Exception as exc:

        error_type = type(exc).__name__

        logger.error(
            "REVIEW | validation failed | error=%s",
            error_type,
        )

        return {

            **update,

            "draft_answer": "",

            "quality_scores": {
                "passed": False,
            },

            "quality_review_reasons": [
                "Edited answer validation failed"
            ],

            "evidence_sufficient": False,

            "assessment": {},

            "compliance_status": "failed",

            "assessment_error": error_type,

            "node_errors": [

                {
                    "node": "human_review",

                    "error": error_type,
                }
            ],
        }


# --------------------------------------------------
# 8. Final response composer
# --------------------------------------------------

def output(state: AgentState) -> dict:

    logger.info(
        "RESPONSE | composing"
    )

    # Semantic rejection is not an evidence failure.
    input_status = state.get("input_status")
    if not state.get("routing_error") and input_status != "allowed":
        messages = {
            "out_of_scope": "Please ask a question related to retail policies or compliance.",
            "prompt_injection_suspected": "This request cannot be processed safely.",
            "harmful_request": "This request cannot be processed safely.",
            "unauthorized_or_confidential_request": "This request seeks restricted information.",
            "clarification_required": "Please clarify the subject or details of your question.",
            "unsupported_lookup": "The requested lookup is not supported by the available data sources.",
        }
        if input_status in messages:
            response = validate_output({
                "status": "rejected",
                "answer": messages[input_status],
                "citations": [],
            }, state)
            if response.get("status") == "rejected":
                response["reason"] = input_status
            return {
                "compliance_status": "skipped",
                "final_response": sanitize(response),
                "task_completed": False,
                "task_failed": False,
            }

    quality = state.get("quality_scores") or {}

    risk = state.get("preliminary_risk", "high")

    status = state.get("compliance_status")

    assessment = state.get("assessment") or {}

    # Low-risk, quality-passed requests can
    # legitimately bypass compliance.

    if (

        status == "pending"

        and quality.get("passed") is True

        and risk == "low"

        and not assessment.get(
            "mandatory_human_review"
        )
    ):

        status = "skipped"

    # Pending validation with failed quality
    # must never be treated as a verified answer.

    elif status == "pending":

        status = "failed"

    response_state = {

        **state,

        "compliance_status": status,
    }

    composed = compose_node(response_state)
    response = composed["final_response"]

    # Existing output security guardrails.

    response = validate_output(

        response,

        response_state,
    )

    response.update(

        request_id=state.get("request_id"),

        route=state.get("route"),

        quality_scores={

            key: value

            for key, value in quality.items()

            if key in (

                "confidence",

                "relevance",

                "faithfulness",

                "passed",
            )
        },

        retry_count=state.get(
            "retry_count", 0
        ),
    )

    return {

        "compliance_status": status,

        "final_response": sanitize(response),
        "task_completed": response.get("status") in ("completed", "reviewed"),
        "task_failed": response.get("status") == "unverified",
    }


# --------------------------------------------------
# 9. Build LangGraph
# --------------------------------------------------

def build_graph(checkpointer=None):

    graph = StateGraph(AgentState)

    nodes = {

        "intent_classification": intent_node,

        "retrieval": retrieval_node,

        "compliance": compliance,

        "reflection": reflect,

        "risk": risk_node,

        "escalation": escalation_manager_node,

        "human_review": review,

        "compose": output,
    }

    node_labels = {

        "intent_classification":
            "Intent Classification Agent",

        "retrieval":
            "Retrieval Agent",

        "compliance":
            "Compliance Validation Agent",

        "reflection":
            "Reflection Agent",

        "risk":
            "Risk Assessment Agent",

        "escalation":
            "Escalation Manager",

        "human_review":
            "Human Review",

        "compose":
            "Response Composer Agent",
    }

    next_steps = {

        "intent_classification": after_intent,

        "retrieval": after_retrieval,

        "compliance": after_compliance,

        "reflection": after_reflection,

        "risk": after_risk,

        "escalation": lambda s: "human_review",

        "human_review": lambda s: "compose",

        "compose": lambda s: "END",
    }

    # Register all nodes with observability.

    for name, node in nodes.items():

        graph.add_node(

            name,

            traced(

                node_labels[name],

                next_step=next_steps[name],

            )(node),
        )

    # Start workflow.

    graph.add_edge(

        START,

        "intent_classification",
    )

    # Intent classification routing.

    graph.add_conditional_edges(

        "intent_classification",

        after_intent,

        {

            "retrieval": "retrieval",

            "compose": "compose",
        },
    )

    # Retrieval and quality threshold routing.

    graph.add_conditional_edges(

        "retrieval",

        after_retrieval,

        {

            "compliance": "compliance",

            "compose": "compose",
        },
    )

    # Business compliance routing.

    graph.add_conditional_edges(

        "compliance",

        after_compliance,

        {

            "reflection": "reflection",

            "risk": "risk",

            "escalation": "escalation",
        },
    )

    # Reflection and bounded retry.

    graph.add_conditional_edges(

        "reflection",

        after_reflection,

        {

            "retrieval": "retrieval",

            "risk": "risk",
        },
    )

    # Risk assessment routing.

    graph.add_conditional_edges(

        "risk",

        after_risk,

        {

            "escalation": "escalation",

            "compose": "compose",
        },
    )

    # Persistent human review.

    graph.add_edge(

        "escalation",

        "human_review",
    )

    graph.add_edge(

        "human_review",

        "compose",
    )

    # Complete workflow.

    graph.add_edge(

        "compose",

        END,
    )

    return graph.compile(

        checkpointer=checkpointer
    )


# --------------------------------------------------
# 10. Persistent PostgreSQL checkpointer
# --------------------------------------------------

_checkpoint_pool = None
_compiled_graph = None
_graph_lock = Lock()


def get_graph():
    global _checkpoint_pool, _compiled_graph

    with _graph_lock:
        if _compiled_graph is not None:
            return _compiled_graph

        dsn = os.getenv("LANGGRAPH_CHECKPOINT_DSN")
        if not dsn:
            raise RuntimeError(
                "LANGGRAPH_CHECKPOINT_DSN required for durable human review"
            )

        from psycopg_pool import ConnectionPool
        from langgraph.checkpoint.postgres import PostgresSaver

        pool = ConnectionPool(
            conninfo=dsn,
            kwargs={"autocommit": True, "prepare_threshold": 0},
            min_size=1,
            max_size=5,
            open=False,
        )
        try:
            pool.open()
            pool.wait()
            saver = PostgresSaver(pool)
            saver.setup()
            graph = build_graph(saver)
        except BaseException:
            pool.close()
            raise

        _checkpoint_pool = pool
        _compiled_graph = graph
        logger.info("CHECKPOINT | connection pool initialized")
        return graph


def close_graph():
    global _checkpoint_pool, _compiled_graph

    with _graph_lock:
        if _checkpoint_pool is not None:
            _checkpoint_pool.close()
            _checkpoint_pool = None
            _compiled_graph = None
            logger.info("CHECKPOINT | connection pool close returned")


# --------------------------------------------------
# 11. Graph execution configuration
# --------------------------------------------------

def config(request_id):

    return {

        "configurable": {

            "thread_id": request_id,
        },

        "recursion_limit": 40,
    }


# --------------------------------------------------
# 12. Final graph response
# --------------------------------------------------

def final(state: AgentState) -> dict:

    if state.get("final_response"):

        return state["final_response"]

    if state.get("routing_error"):

        return {

            "request_id": state.get(
                "request_id"
            ),

            "status": "unverified",

            "answer": (

                "Unable to verify this request "
                "using the available sources."
            ),

            "citations": [],
        }

    escalation = state.get("escalation") or {}

    # Human review interrupted graph execution.

    if (

        escalation

        and state.get("needs_human_review") is True

        and not state.get("review_decision")
    ):

        return {

            "request_id": state.get(
                "request_id"
            ),

            "status": "pending_human_review",

            "retry_count": state.get("retry_count", 0),
            "quality_scores": {
                key: value for key, value in (state.get("quality_scores") or {}).items()
                if key in ("confidence", "relevance", "faithfulness", "passed")
            },
            "evidence_sufficient": state.get("evidence_sufficient") is True,

            "answer": (

                "This request requires authorized "
                "human review."
            ),

            "route": state.get("effective_retrieval_route") or (state.get("current_plan") or {}).get("route") or state.get("route"),

            "risk_level": (

                state.get("risk_assessment") or {}

            ).get(

                "risk_level",

                state.get("preliminary_risk"),
            ),

            "confidence": (

                state.get("quality_scores") or {}

            ).get("confidence"),

            "citations": [],

            "escalation": {

                "required": True,

                "status": escalation.get(
                    "status"
                ),

                "escalation_id": escalation.get(
                    "escalation_id"
                ),
            },
        }

    return {

        "request_id": state.get("request_id"),

        "status": "unverified",

        "answer": (
            "No verified answer is available."
        ),

        "citations": [],
    }


# --------------------------------------------------
# 13. Execute agent workflow
# --------------------------------------------------

def run_agents(

    question,

    *,

    session_id=None,

    user_id="anonymous",

    user_roles=None,

    history=None,
):

    rid = (

        trace_request_id.get()

        or "req-" + uuid.uuid4().hex
    )

    token = request_context.set(rid)

    try:

        logger.info(
            "GRAPH | started"
        )

        state = get_graph().invoke(

            {

                "request_id": rid,

                "session_id": session_id or rid,

                "query": question,

                "user_id": user_id,

                "user_roles": user_roles or [],

                "history": history or [],

                "top_k": 5,

                "retry_count": 0,

                "quality_scores": {},

                "quality_review_reasons": [],

                "evidence_sufficient": False,

                "assessment": {},

                "compliance_status": "pending",

                "reflection_analysis": "",

                "risk_assessment": {},

                "needs_human_review": False,

                "review_reasons": [],

                "node_errors": [],

                "plan_history": [],
            },

            config(rid),
        )

        record_scores(state)

        response = dict(final(state))

        # Internal API metadata; do not expose directly to clients.
        if state.get("input_status") == "allowed" and not state.get("routing_error"):
            response["_resolved_query"] = state.get("query")

        logger.info(

            "GRAPH | status=%s",

            response.get("status"),
        )

        return response

    finally:

        request_context.reset(token)


# --------------------------------------------------
# 14. Resume persistent human review
# --------------------------------------------------

def resume_review(request_id, decision):

    with query_trace(request_id) as obs:

        result = _resume_review(

            request_id,

            decision,
        )

        trace_result(obs, result)

        return result


def _resume_review(request_id, decision):

    graph = get_graph()

    cfg = config(request_id)

    snapshot = graph.get_state(cfg)

    if "human_review" not in snapshot.next:

        raise ValueError(
            "No pending review"
        )

    token = request_context.set(request_id)

    try:

        logger.info(
            "REVIEW | resuming"
        )

        state = graph.invoke(

            Command(resume=decision),

            cfg,
        )

        record_scores(state)

        return final(state)

    finally:

        request_context.reset(token)
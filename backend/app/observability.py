"""Privacy-minimized Langfuse tracing.

Telemetry observes the workflow but never
controls business decisions.
"""

import logging
import os
import uuid
import time

from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from functools import wraps, lru_cache


log = logging.getLogger(__name__)


request_id = ContextVar(
    "langfuse_request_id",
    default=None,
)

_active = ContextVar(
    "langfuse_active",
    default=False,
)

_root = ContextVar(
    "langfuse_root",
    default=None,
)


# Request-local UI events, independent of Langfuse availability.
progress_sink = ContextVar("progress_sink", default=None)


def emit_progress(stage, status, **metadata):
    sink = progress_sink.get()
    if sink is not None:
        try:
            sink({"stage": stage, "status": status, **metadata})
        except Exception:
            log.warning("UI progress delivery unavailable")


def progress_details(name, state, result):
    merged = {**state, **result}
    details = {"retry_count": merged.get("retry_count", 0)}
    if name == "Intent Classification Agent":
        plan = merged.get("current_plan") or {}
        route = plan.get("route")
        risk = merged.get("preliminary_risk")
        if route in ("rag", "sql", "hybrid"):
            details["route"] = route
        if risk in ("low", "high", "medium"):
            details["risk_level"] = risk
    elif name == "Retrieval Agent":
        details["document_count"] = len(merged.get("documents") or [])
        sql = merged.get("sql") or {}
        if isinstance(sql, dict) and isinstance(sql.get("results"), list):
            details["sql_row_count"] = len(sql["results"])
    elif name == "Compliance Validation Agent":
        status = merged.get("compliance_status")
        if status in ("passed", "failed", "skipped", "pending"):
            details["validation_status"] = status
        assessment = merged.get("assessment") or {}
        for key in ("findings", "policy_issues", "missing_information", "blocking_information"):
            if isinstance(assessment.get(key), list):
                details[key + "_count"] = len(assessment[key])
    elif name == "Risk Assessment Agent":
        details["requires_review"] = merged.get("needs_human_review") is True
    elif name == "Response Composer Agent":
        status = (merged.get("final_response") or {}).get("status")
        if status in ("completed", "reviewed", "unverified", "rejected", "blocked", "awaiting_information", "pending_human_review"):
            details["response_status"] = status
    return details


# --------------------------------------------------
# 1. Initialize Langfuse
# --------------------------------------------------

@lru_cache(maxsize=1)
def client():

    if not (
        os.getenv("LANGFUSE_PUBLIC_KEY")
        and os.getenv("LANGFUSE_SECRET_KEY")
    ):

        return None

    try:

        from langfuse import get_client

        return get_client()

    except Exception:

        log.warning(
            "Langfuse initialization unavailable"
        )

        return None


# --------------------------------------------------
# 2. Safely update observations
# --------------------------------------------------

def update(obs, **kwargs):

    if obs is None:

        return

    try:

        obs.update(**kwargs)

    except Exception:

        log.warning(
            "Langfuse observation update failed"
        )


# --------------------------------------------------
# 3. Create observation spans
# --------------------------------------------------

@contextmanager
def observation(
    name,
    *,
    kind="span",
    root=False,
    rid=None,
):

    stack = ExitStack()

    obs = None

    token = None

    try:

        c = client() if root or _active.get() else None

        if c is not None:

            options = {

                "name": name,

                "as_type": kind,
            }

            if root:

                options["trace_context"] = {

                    "trace_id": c.create_trace_id(
                        seed=rid
                    ),
                }

            obs = stack.enter_context(

                c.start_as_current_observation(
                    **options
                )
            )

            if root:

                token = _active.set(True)

    except Exception:

        log.warning(

            "Langfuse observation unavailable: %s",

            name,
        )

    try:

        yield obs

    except BaseException as exc:

        # Never export raw exception messages,
        # stack traces or sensitive payloads.

        metadata = {}

        if getattr(exc, "code", None) == "content_filter":

            metadata["error_code"] = "content_filter"

        update(

            obs,

            level="ERROR",

            status_message=type(exc).__name__,

            metadata=metadata,
        )

        raise

    finally:

        try:

            stack.close()

        except Exception:

            log.warning(
                "Langfuse observation close failed"
            )

        if token is not None:

            _active.reset(token)


# --------------------------------------------------
# 4. Allowed telemetry fields
# --------------------------------------------------

FIELDS = {

    # Request and answer

    "query",
    "question",
    "draft_answer",
    "answer",
    "status",

    # Intent and retrieval plan
    "input_status",

    "route",
    "routing_reason",
    "routing_error",
    "preliminary_risk",
    "current_plan",
    "document_question",
    "sql_question",
    "reason",

    # Retrieval

    "effective_retrieval_route",
    "candidate_document_count",
    "retrieval_error",
    "sql_error",
    "assessment_error",
    "evidence_sufficient",

    # Quality evaluation

    "quality_scores",
    "quality_review_reasons",
    "relevance",
    "faithfulness",
    "confidence",
    "passed",
    "thresholds",
    "explanation",
    "failure_reasons",

    # Compliance

    "assessment",
    "compliance_status",
    "policy_validation",
    "mandatory_human_review",
    "risk_upgrade_required",
    "policy_issues",
    "missing_information",

    # Reflection

    "reflection_analysis",
    "retry_count",
    "plan_history",
    "retry_recommended",

    # Risk

    "risk_assessment",
    "risk_level",
    "rationale",
    "needs_human_review",
    "review_reasons",
    "review_reason",
    "triggers",

    # Escalation and human review

    "escalation",
    "escalation_id",
    "priority",
    "recommended_reviewer",
    "notification_sent",
    "review_decision",
    "decision",

    # Final response

    "final_response",
    "task_completed",
    "task_failed",
    "guardrail_flags",
    "allowed",

    # Execution tracking

    "next_step",
    "node_errors",
    "node",
    "error",
}


# --------------------------------------------------
# 5. Privacy-minimized telemetry
# --------------------------------------------------

def summary(value):

    from app.security.guardrails import mask_pii

    if isinstance(value, dict):

        return {

            key: summary(item)

            for key, item in value.items()

            if key in FIELDS
        }

    if isinstance(value, (list, tuple)):

        return [
            summary(item)
            for item in value
        ]

    if isinstance(value, str):

        return (

            mask_pii(value)

            if value.strip()

            else value
        )

    if value is None or isinstance(
        value,
        (bool, int, float),
    ):

        return value

    return None


def capture(obs, field, value):

    if obs is None:

        return

    try:

        update(
            obs,
            **{field: summary(value)},
        )

    except Exception:

        update(

            obs,

            **{
                field: {
                    "status": (
                        "PII protection unavailable; "
                        "data omitted"
                    )
                }
            },
        )


# --------------------------------------------------
# 6. Record request input
# --------------------------------------------------

def trace_input(question):

    obs = _root.get()
    if obs is None:
        return

    try:
        payload = summary({"question": question})
    except Exception:
        payload = {"status": "PII protection unavailable; data omitted"}

    update(obs, input=payload)
    update_trace = getattr(obs, "update_trace", None)
    if callable(update_trace):
        try:
            update_trace(input=payload)
        except Exception as exc:
            log.warning("Langfuse trace input unavailable | error=%s", type(exc).__name__)
    else:
        log.debug("Langfuse trace input stored on root observation")


# --------------------------------------------------
# 7. Trace individual agent execution
# --------------------------------------------------

def traced(name, next_step=None):

    def decorate(fn):

        @wraps(fn)
        def wrapped(state):

            with observation(name) as obs:

                capture(
                    obs,
                    "input",
                    state,
                )

                # Execute the actual agent once.

                started = time.monotonic()
                attempt = state.get("retry_count", 0)
                emit_progress(name, "running", retry_count=attempt)
                try:
                    result = fn(state)
                except BaseException as exc:
                    emit_progress(name, "waiting" if type(exc).__name__ == "GraphInterrupt" else "failed", retry_count=attempt)
                    raise
                try:
                    details = progress_details(name, state, result)
                    details["duration_ms"] = round((time.monotonic() - started) * 1000)
                    log.info(
                        "AGENT_PERFORMANCE | agent=%s | duration_ms=%s | retry=%s",
                        name,
                        details["duration_ms"],
                        attempt,
                    )
                    status = "completed"
                    if name == "Compliance Validation Agent" and result.get("compliance_status") == "failed":
                        status = "failed"
                    if name == "Retrieval Agent" and result.get("retrieval_error"):
                        status = "failed"
                    if name == "Reflection Agent":
                        details["retry_count"] = attempt
                        details["retry_initiated"] = result.get("retry_count", attempt) > attempt
                        if details["retry_initiated"]:
                            details["revised_route"] = (result.get("current_plan") or {}).get("route")
                    emit_progress(name, status, **details)
                    if name == "Retrieval Agent":
                        scores = result.get("quality_scores") or {}
                        numeric = {k: scores[k] for k in ("relevance", "faithfulness", "confidence") if isinstance(scores.get(k), (int, float)) and not isinstance(scores[k], bool) and 0 <= scores[k] <= 1}
                        if numeric:
                            emit_progress("Quality Check", "completed" if scores.get("passed") is True else "failed", retry_count=attempt, quality_scores=numeric, evidence_sufficient=result.get("evidence_sufficient") is True)
                        else:
                            emit_progress("Quality Check", "unavailable", retry_count=attempt)
                except Exception:
                    log.warning("UI progress summary unavailable")

                if obs is not None:

                    try:

                        payload = dict(result)

                        if next_step is not None:

                            payload["next_step"] = next_step({

                                **state,

                                **result,
                            })

                        capture(

                            obs,

                            "output",

                            payload,
                        )

                    except Exception:

                        log.warning(

                            "Langfuse agent output "
                            "capture failed: %s",

                            name,
                        )

                return result

        return wrapped

    return decorate


# --------------------------------------------------
# 8. Create request-level trace
# --------------------------------------------------

@contextmanager
def query_trace(rid=None):

    rid = rid or "req-" + uuid.uuid4().hex

    token = request_id.set(rid)

    try:

        with observation(

            "retail-policy-query",

            root=True,

            rid=rid,

        ) as obs:

            root_token = _root.set(obs)

            try:

                yield obs

            finally:

                _root.reset(root_token)

    finally:

        request_id.reset(token)


# --------------------------------------------------
# 9. Record final response
# --------------------------------------------------

def trace_result(obs, result):

    if obs is None:
        return

    try:
        payload = summary(result)
    except Exception:
        payload = {"status": "PII protection unavailable; data omitted"}

    update(obs, output=payload)
    update_trace = getattr(obs, "update_trace", None)
    if callable(update_trace):
        try:
            fields = {"name": "retail-policy-query", "output": payload}
            sid = result.get("session_id")
            if sid:
                fields["session_id"] = sid
            update_trace(**fields)
        except Exception as exc:
            log.warning("Langfuse trace metadata update failed | error=%s", type(exc).__name__)
    else:
        log.debug("Langfuse trace output stored on root observation")


# --------------------------------------------------
# 10. Record existing evaluation scores
# --------------------------------------------------

def record_scores(state):

    if not _active.get():

        return

    try:

        c = client()

        rid = request_id.get()

        if not c or not rid:

            return

        trace_id = c.create_trace_id(
            seed=rid
        )

        quality = state.get("quality_scores") or {}

        scores = {

            "relevance": quality.get("relevance"),

            "faithfulness": quality.get("faithfulness"),

            "confidence": quality.get("confidence"),

            "quality_passed": quality.get("passed"),

            "evidence_sufficient": state.get(
                "evidence_sufficient"
            ),

            "needs_human_review": state.get(
                "needs_human_review"
            ),

            "retry_count": state.get(
                "retry_count"
            ),
        }

        compliance_status = state.get(
            "compliance_status"
        )

        # Record the existing compliance result.
        # Skipped compliance is not a failed check.

        if compliance_status in ("passed", "failed"):

            scores["compliance_passed"] = (
                compliance_status == "passed"
            )

        for name, value in scores.items():

            if not isinstance(
                value,
                (int, float, bool),
            ):

                continue

            try:

                c.create_score(

                    trace_id=trace_id,

                    name=name,

                    value=float(value),
                )

            except Exception:

                log.warning(

                    "Langfuse score recording failed: %s",

                    name,
                )

    except Exception:

        log.warning(
            "Langfuse score recording unavailable"
        )
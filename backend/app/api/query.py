"""User query endpoint.

Responsibilities:
- Authentication
- Input guardrails
- PII protection
- Conversation history for Intent Agent
- Session management
- Agent Graph execution
- Conversation persistence
"""

import asyncio
import json
import logging

from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from sqlalchemy import text

from app.observability import (
    query_trace,
    trace_result,
    observation,
    capture,
    trace_input,
    progress_sink,
)

from app.api.deps import require_local

from app.security.auth import current_user

from app.database.app_store import tx

from app.graph.agent_graph import run_agents

from app.models.schema import QueryRequest

from app.security.guardrails import (
    check_input,
    mask_pii,
    PiiProtectionError,
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/query",
    tags=["Query"],
    dependencies=[Depends(require_local)],
)


HISTORY_TURNS = 10


# --------------------------------------------------
# 1. Guardrail response messages
# --------------------------------------------------

GUARDRAIL_MESSAGES = {

    "unsupported_lookup": (
        "This lookup cannot be performed using "
        "the available data or masked identifiers."
    ),

    "clarification_required": (
        "Please clarify your retail policy question."
    ),

    "out_of_scope": (
        "I can help with retail policies, supplier "
        "and vendor management, and compliance "
        "requirements. Please ask a question "
        "related to these topics."
    ),

    "harmful_request": (
        "I can't assist with that request. "
        "Please ask about safe retail operations "
        "or compliance topics."
    ),

    "prompt_injection_suspected": (
        "I couldn't process this request. "
        "Please rephrase your retail-related question."
    ),

    "unauthorized_or_confidential_request": (
        "I can't provide restricted information "
        "or perform unauthorized actions."
    ),

    "empty_query": (
        "Please enter a retail-related question."
    ),

    "query_too_long": (
        "Please shorten your question and try again."
    ),
}


GUARDRAIL_PRIORITY = [

    "harmful_request",

    "unauthorized_or_confidential_request",

    "prompt_injection_suspected",

    "query_too_long",

    "empty_query",

    "unsupported_lookup",

    "clarification_required",

    "out_of_scope",
]


BLOCKING_FLAGS = {

    "empty_query",

    "query_too_long",

    "harmful_request",

    "prompt_injection_suspected",

    "unauthorized_or_confidential_request",
}


# --------------------------------------------------
# 2. Guardrail rejection response
# --------------------------------------------------

def rejected_response(flags: list[str], *, stage: str = "unknown") -> dict:

    reason = next(

        (
            flag
            for flag in GUARDRAIL_PRIORITY
            if flag in flags
        ),

        "out_of_scope",
    )

    logger.info(

        "GUARDRAIL | stage=%s | rejected | reason=%s",

        stage, reason,
    )

    return {

        "status": "rejected",

        "answer": GUARDRAIL_MESSAGES[reason],

        "reason": reason,
    }


# --------------------------------------------------
# 3. PII protection
# --------------------------------------------------

async def sanitize_text(value: str) -> str:

    try:

        return await run_in_threadpool(
            mask_pii,
            value,
        )

    except PiiProtectionError:

        raise HTTPException(

            status_code=503,

            detail="PII protection unavailable",

        ) from None


def sanitize_response(value, path=()):

    """Mask response text while preserving
    application-generated correlation identifiers.
    """

    protected_paths = {

        ("request_id",),

        ("session_id",),

        ("response_id",),

        ("escalation", "escalation_id"),
    }

    if isinstance(value, str):

        if path in protected_paths:

            return value

        return mask_pii(value)

    if isinstance(value, dict):

        return {

            key: sanitize_response(
                item,
                path + (key,),
            )

            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [

            sanitize_response(
                item,
                path + (index,),
            )

            for index, item in enumerate(value)
        ]

    return value


# --------------------------------------------------
# 4. Load session history
# --------------------------------------------------

def load_history(session_id: str, owner_id: str):

    with tx() as conn:

        exists = conn.execute(

            text("""
                SELECT 1
                FROM api_sessions
                WHERE session_id = :id
                AND owner_id = :owner
            """),

            {
                "id": session_id,
                "owner": owner_id,
            },

        ).scalar()

        if not exists:

            raise HTTPException(

                status_code=404,

                detail=(
                    "Session not found; create one "
                    "with POST /api/sessions"
                ),
            )

        rows = conn.execute(

            text("""
                SELECT question, answer, result
                FROM api_messages
                WHERE session_id = :id
                ORDER BY created_at DESC
                LIMIT :n
            """),

            {
                "id": session_id,
                "n": HISTORY_TURNS,
            },

        ).mappings().all()

    return [

        {
            "question": str((row["result"] or {}).get("rewritten_query") or row["question"] or ""),
            "answer": str(row["answer"] or ""),
        }

        for row in reversed(rows)
    ]


# --------------------------------------------------
# 5. Create a new session
# --------------------------------------------------

def create_session(owner_id: str) -> str:

    session_id = str(uuid4())

    with tx() as conn:

        conn.execute(

            text("""
                INSERT INTO api_sessions(
                    session_id,
                    owner_id
                )
                VALUES (:id, :owner)
            """),

            {
                "id": session_id,
                "owner": owner_id,
            },
        )

    return session_id


# --------------------------------------------------
# 6. Save conversation
# --------------------------------------------------

def save_message(
    response_id: str,
    session_id: str,
    question: str,
    result: dict,
):

    with tx() as conn:

        conn.execute(

            text("""
                INSERT INTO api_messages(
                    response_id,
                    session_id,
                    question,
                    answer,
                    result
                )
                VALUES (
                    :id,
                    :sid,
                    :q,
                    :a,
                    CAST(:result AS jsonb)
                )
            """),

            {
                "id": response_id,

                "sid": session_id,

                "q": question,

                "a": result["answer"],

                "result": json.dumps(
                    result,
                    default=str,
                ),
            },
        )


# --------------------------------------------------
# 7. Query endpoint
# --------------------------------------------------

@router.post("", summary="Query")
async def query(
    body: QueryRequest,
    user: dict = Depends(current_user),
):

    with query_trace() as obs:

        result = await _query(body, user)

        trace_result(obs, result)

        return result


# --------------------------------------------------
# 8. Query processing
# --------------------------------------------------

async def _query(body, user):

    with observation("Input Guardrails") as guard:

        # ------------------------------------------
        # 1. Initial input safety validation
        # ------------------------------------------

        initial_check = check_input(body.query)

        if BLOCKING_FLAGS.intersection(
            initial_check.flags
        ):

            result = rejected_response(
                initial_check.flags, stage="initial_input"
            )

            capture(guard, "output", result)

            return result

        # ------------------------------------------
        # 2. Protect user input
        # ------------------------------------------

        safe_query = await sanitize_text(
            body.query
        )

        logger.info("GUARDRAIL | stage=initial_input | passed | pii_changed=%s", safe_query != body.query)

        trace_input(safe_query)

        capture(

            guard,

            "input",

            {"question": safe_query},
        )

        # ------------------------------------------
        # 3. Load session and conversation history
        # ------------------------------------------

        session_id = (

            str(body.session_id)

            if body.session_id

            else None
        )

        history = []

        if session_id:

            rows = await run_in_threadpool(

                load_history,

                session_id,

                user["sub"],
            )

            history = [

                {
                    "question": await sanitize_text(
                        row["question"]
                    ),

                    "answer": await sanitize_text(
                        row["answer"]
                    ),
                }

                for row in rows
            ]

        # Intent Agent handles semantic validation and context resolution.
        # Session must exist before graph execution for escalation.
        if session_id is None:

            session_id = await run_in_threadpool(

                create_session,

                user["sub"],
            )

        capture(

            guard,

            "output",

            {
                "initial_guardrails_passed": True,

                "question": safe_query,
            },
        )

    # ----------------------------------------------
    # 7. Execute Agent Graph
    # ----------------------------------------------

    logger.info(
        "QUERY | executing graph"
    )

    try:

        result = await run_in_threadpool(

            run_agents,

            safe_query,

            session_id=session_id,

            user_id=user["sub"],

            user_roles=user["roles"],

            history=history,
        )

    except (ValueError, PermissionError):

        logger.warning(
            "QUERY | rejected by workflow"
        )

        raise HTTPException(

            status_code=400,

            detail="Unable to process this request.",

        ) from None

    except Exception as exc:

        logger.error(

            "QUERY | workflow failed | error=%s",

            type(exc).__name__,
        )

        raise HTTPException(

            status_code=500,

            detail="Agent workflow failed.",

        ) from None

    # ----------------------------------------------
    # 8. Prepare public response
    # ----------------------------------------------

    if not isinstance(result, dict):

        raise HTTPException(

            status_code=500,

            detail="Invalid workflow response",
        )

    if result.get("status") == "rejected":
        return rejected_response([result.get("reason") or "out_of_scope"], stage="workflow")

    effective_query = result.get("_resolved_query") or safe_query

    result = {

        key: value

        for key, value in result.items()

        if not key.startswith("_")
    }

    result["answer"] = str(
        result.get("answer") or ""
    )

    result["query"] = safe_query

    result["session_id"] = session_id

    if effective_query != safe_query:

        result["rewritten_query"] = effective_query

    # ----------------------------------------------
    # 9. Final response PII protection
    # ----------------------------------------------

    try:

        result = await run_in_threadpool(

            sanitize_response,

            result,
        )

    except PiiProtectionError:

        raise HTTPException(

            status_code=503,

            detail="PII protection unavailable",

        ) from None

    # ----------------------------------------------
    # 10. Save conversation
    # ----------------------------------------------

    response_id = str(uuid4())

    await run_in_threadpool(

        save_message,

        response_id,

        session_id,

        safe_query,

        result,
    )

    # ----------------------------------------------
    # 11. Return final response
    # ----------------------------------------------

    return {

        **result,

        "response_id": response_id,

        "session_id": session_id,
    }

@router.post("/stream", summary="Query with execution progress")
async def query_stream(body: QueryRequest, user: dict = Depends(current_user)):
    async def events():
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()

        def send(event):
            loop.call_soon_threadsafe(queue.put_nowait, ("progress", event))

        async def execute():
            token = progress_sink.set(send)
            try:
                result = await query(body, user)
                await queue.put(("result", result))
            except HTTPException as exc:
                await queue.put(("error", {"status_code": exc.status_code, "detail": "Unable to process this request."}))
            except Exception:
                logger.error("Streaming query failed")
                await queue.put(("error", {"status_code": 500, "detail": "Agent workflow failed."}))
            finally:
                progress_sink.reset(token)
                await queue.put(("end", {}))

        task = asyncio.create_task(execute())
        try:
            while True:
                try:
                    kind, payload = await asyncio.wait_for(queue.get(), timeout=15)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if kind == "end":
                    break
                yield f"event: {kind}\ndata: {json.dumps(payload, default=str)}\n\n"
        finally:
            # Do not cancel an in-flight workflow with possible durable side effects.
            # Its normal persistence and review handling must finish.
            if task.done():
                await task

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

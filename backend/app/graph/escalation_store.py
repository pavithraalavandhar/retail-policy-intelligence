"""Durable PostgreSQL escalation case storage.

Supports duplicate prevention, atomic reviewer
decisions and safe replay of identical decisions.
"""

import json

from datetime import datetime, timezone

from sqlalchemy import text

from app.database.app_store import tx


VALID_DECISIONS = {

    "approved",

    "edited",

    "rejected",

    "needs_more_information",
}


# --------------------------------------------------
# 1. Save escalation case
# --------------------------------------------------

def save_case(packet: dict) -> bool:

    """Return True for a new case, False if it exists."""

    with tx() as conn:

        inserted = conn.execute(

            text("""
                INSERT INTO api_escalations (
                    escalation_id,
                    request_id,
                    status,
                    packet
                )
                VALUES (
                    :id,
                    :rid,
                    :status,
                    CAST(:packet AS jsonb)
                )
                ON CONFLICT (escalation_id)
                DO NOTHING
                RETURNING escalation_id
            """),

            {
                "id": packet["escalation_id"],

                "rid": packet["request_id"],

                "status": packet["status"],

                "packet": json.dumps(
                    packet,
                    default=str,
                ),
            },

        ).scalar()

    return inserted is not None


# --------------------------------------------------
# 2. Retrieve a single case
# --------------------------------------------------

def get_case(
    escalation_id: str,
) -> dict | None:

    with tx() as conn:

        row = conn.execute(

            text("""
                SELECT packet
                FROM api_escalations
                WHERE escalation_id = :id
            """),

            {"id": escalation_id},

        ).scalar()

    return row


# --------------------------------------------------
# 3. List escalation cases
# --------------------------------------------------

def list_cases(
    status: str | None = None,
) -> list[dict]:

    with tx() as conn:

        if status is None:

            rows = conn.execute(

                text("""
                    SELECT packet
                    FROM api_escalations
                    ORDER BY created_at DESC
                    LIMIT 100
                """)

            ).scalars().all()

        else:

            rows = conn.execute(

                text("""
                    SELECT packet
                    FROM api_escalations
                    WHERE status = :status
                    ORDER BY created_at DESC
                    LIMIT 100
                """),

                {"status": status},

            ).scalars().all()

    return list(rows)


# --------------------------------------------------
# 4. Record reviewer decision
# --------------------------------------------------

def record_decision(
    escalation_id: str,
    decision: dict,
) -> dict:

    """Atomically record a reviewer decision.

    Identical decision replays are safe.
    Conflicting decisions are rejected.
    """

    review_type = decision.get("decision")

    if review_type not in VALID_DECISIONS:

        raise ValueError(
            "Invalid reviewer decision"
        )

    reviewer_id = decision.get("reviewer_id")

    if (

        not isinstance(reviewer_id, str)

        or not reviewer_id.strip()
    ):

        raise ValueError(
            "Reviewer identity is required"
        )

    edited_answer = decision.get("edited_answer")

    if review_type == "edited":

        if (

            not isinstance(edited_answer, str)

            or not edited_answer.strip()
        ):

            raise ValueError(
                "Edited answer is required"
            )

        edited_answer = edited_answer.strip()

    else:

        edited_answer = None

    incoming = {

        **decision,

        "reviewer_id": reviewer_id.strip(),

        "edited_answer": edited_answer,
    }

    incoming.pop("decided_at", None)

    with tx() as conn:

        row = conn.execute(

            text("""
                SELECT packet
                FROM api_escalations
                WHERE escalation_id = :id
                FOR UPDATE
            """),

            {"id": escalation_id},

        ).scalar()

        if row is None:

            raise KeyError(escalation_id)

        # ------------------------------------------
        # Safe replay after checkpoint failure
        # ------------------------------------------

        if row["status"] == "reviewed":

            existing = dict(
                row.get("decision") or {}
            )

            existing.pop("decided_at", None)

            if existing == incoming:

                return row

            raise ValueError(

                "Case already reviewed with "

                "a different decision"
            )

        # ------------------------------------------
        # Only pending cases can receive decisions
        # ------------------------------------------

        if row["status"] != "pending_human_review":

            raise ValueError(
                "Case is not awaiting human review"
            )

        updated = {

            **row,

            "status": "reviewed",

            "decision": {

                **incoming,

                "decided_at": datetime.now(
                    timezone.utc
                ).isoformat(),
            },
        }

        conn.execute(

            text("""
                UPDATE api_escalations
                SET
                    status = :status,
                    packet = CAST(:packet AS jsonb)
                WHERE escalation_id = :id
            """),

            {
                "id": escalation_id,

                "status": "reviewed",

                "packet": json.dumps(
                    updated,
                    default=str,
                ),
            },
        )

    return updated


# --------------------------------------------------
# 5. Persist resumed graph result
# --------------------------------------------------

def save_review_result(
    escalation_id: str,
    result: dict,
) -> None:

    """Persist the final graph response and update
    the original conversation message atomically.
    """

    if result.get("status") in (

        None,

        "pending_human_review",
    ):

        raise ValueError(
            "A final review response is required"
        )

    if not isinstance(result.get("answer"), str):

        raise ValueError(
            "Final response answer is required"
        )

    with tx() as conn:

        row = conn.execute(

            text("""
                SELECT packet
                FROM api_escalations
                WHERE escalation_id = :id
                FOR UPDATE
            """),

            {"id": escalation_id},

        ).scalar()

        if row is None:

            raise KeyError(escalation_id)

        if (

            row.get("status") != "reviewed"

            or not row.get("decision")
        ):

            raise ValueError(

                "Reviewer decision must be recorded "

                "before saving the final result"
            )

        # Ensure the result belongs to this case.

        if result.get("request_id") != row["request_id"]:

            raise ValueError(
                "Review result request ID mismatch"
            )

        final_result = {

            key: value

            for key, value in result.items()

            if not key.startswith("_")
        }

        updated = {

            **row,

            "final_result": final_result,
        }

        conn.execute(

            text("""
                UPDATE api_escalations
                SET packet = CAST(:packet AS jsonb)
                WHERE escalation_id = :id
            """),

            {
                "id": escalation_id,

                "packet": json.dumps(
                    updated,
                    default=str,
                ),
            },
        )

        # Replace the previous pending response
        # with the final graph response.

        conn.execute(

            text("""
                UPDATE api_messages
                SET
                    answer = :answer,
                    result = CAST(:result AS jsonb)
                WHERE result->>'request_id' = :rid
                  AND session_id = :sid
            """),

            {
                "answer": final_result["answer"],

                "result": json.dumps(
                    final_result,
                    default=str,
                ),

                "rid": row["request_id"],

                "sid": row["session_id"],
            },
        )
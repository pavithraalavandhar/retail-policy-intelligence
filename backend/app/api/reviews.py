"""Authorized human review endpoints; no automatic approval."""

import logging

from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool

from app.security.auth import require_reviewer

from app.graph.escalation_store import (
    get_case,
    list_cases,
    save_review_result,
)

from app.graph.agent_graph import resume_review

from app.agent.escalation_agent import ReviewDecision

from app.notifications.email import notify_escalation


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/reviews",
    tags=["Human review"],
)


# --------------------------------------------------
# 1. Reviewer authorization
# --------------------------------------------------

def can_review_case(
    packet: dict,
    user: dict,
) -> bool:

    roles = set(user.get("roles") or [])

    team = packet.get("recommended_reviewer")

    # Legal cases require explicit legal authorization.
    if team == "legal":
        return "legal" in roles

    # Administrators can manage non-legal cases.
    if "admin" in roles:
        return True

    if team == "compliance":
        return "compliance" in roles

    if team in ("vendor_risk", "security", "ethics"):
        return team in roles

    # Unknown reviewer categories fail closed.
    return False


def authorized_case(
    case_id: str,
    user: dict,
) -> dict:

    packet = get_case(case_id)

    if packet is None:
        raise HTTPException(
            status_code=404,
            detail="Case not found",
        )

    if not can_review_case(packet, user):

        logger.warning(
            "REVIEW | case access denied"
        )

        raise HTTPException(
            status_code=403,
            detail="Not authorized to review this case",
        )

    return packet


# --------------------------------------------------
# 2. List authorized escalation cases
# --------------------------------------------------

@router.get("")
def cases(
    status: str | None = None,
    user: dict = Depends(require_reviewer),
):

    packets = list_cases(status)

    return {
        "cases": [
            packet
            for packet in packets
            if can_review_case(packet, user)
        ]
    }


# --------------------------------------------------
# 3. Retrieve an escalation case
# --------------------------------------------------

@router.get("/{case_id}")
def case(
    case_id: str,
    user: dict = Depends(require_reviewer),
):

    return authorized_case(case_id, user)


# --------------------------------------------------
# 4. Submit human review decision
# --------------------------------------------------

@router.post("/{case_id}/decision")
async def decide(
    case_id: str,
    body: ReviewDecision,
    user: dict = Depends(require_reviewer),
):

    packet = await run_in_threadpool(
        authorized_case,
        case_id,
        user,
    )

    if packet.get("status") != "pending_human_review":

        raise HTTPException(
            status_code=409,
            detail="Case is not pending human review",
        )

    if body.decision == "edited":

        if not (body.edited_answer or "").strip():

            raise HTTPException(
                status_code=422,
                detail="Edited answer is required",
            )

    decision = {
        **body.model_dump(),

        # Reviewer identity comes from verified JWT.
        "reviewer_id": user["sub"],
    }

    try:

        result = await run_in_threadpool(
            resume_review,
            packet["request_id"],
            decision,
        )

    except (ValueError, KeyError):

        logger.warning(
            "REVIEW | decision could not be processed"
        )

        raise HTTPException(
            status_code=409,
            detail="Unable to process review decision",
        ) from None

    await run_in_threadpool(
        save_review_result,
        case_id,
        result,
    )

    logger.info(
        "REVIEW | decision processed"
    )

    return {
        "case_id": case_id,
        "result": result,
    }


# --------------------------------------------------
# 5. Retry escalation notification
# --------------------------------------------------

@router.post(
    "/{case_id}/notify",
    summary="Retry escalation email",
)
async def resend_notification(
    case_id: str,
    user: dict = Depends(require_reviewer),
):

    packet = await run_in_threadpool(
        authorized_case,
        case_id,
        user,
    )

    if packet.get("status") != "pending_human_review":

        raise HTTPException(
            status_code=409,
            detail="Only pending cases can be notified",
        )

    sent = await run_in_threadpool(
        notify_escalation,
        packet,
    )

    if not sent:

        raise HTTPException(
            status_code=503,
            detail=(
                "SMTP notification failed; "
                "case remains pending"
            ),
        )

    return {
        "case_id": case_id,
        "notification_sent": True,
    }
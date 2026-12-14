"""SMTP notification for human escalation.

Sensitive evidence remains inside the
authorized review dashboard.
"""

import logging
import os
import smtplib
import ssl

from email.message import EmailMessage


logger = logging.getLogger(__name__)


def notify_escalation(packet: dict) -> bool:

    """Send an escalation notification.

    Returns True when SMTP accepts the message,
    otherwise False.
    """

    # ----------------------------------------------
    # 1. SMTP configuration
    # ----------------------------------------------

    host = os.getenv("SMTP_HOST")

    username = os.getenv("SMTP_USERNAME")

    password = os.getenv("SMTP_PASSWORD")

    sender = os.getenv("APPLICATION_EMAIL")

    recipient = os.getenv("SUPPORT_EMAIL")

    dashboard_url = os.getenv(
        "REVIEW_DASHBOARD_URL", ""
    )

    if not all((
        host,
        username,
        password,
        sender,
        recipient,
    )):

        logger.warning(
            "SMTP | notification skipped: "
            "configuration incomplete"
        )

        return False

    # ----------------------------------------------
    # 2. Existing escalation information
    # ----------------------------------------------

    escalation_id = packet.get("escalation_id")

    priority = packet.get("priority")

    team = packet.get("recommended_reviewer")

    if not all((
        escalation_id,
        priority,
        team,
    )):

        logger.warning(
            "SMTP | incomplete escalation information"
        )

        return False

    # ----------------------------------------------
    # 3. Prepare notification
    # ----------------------------------------------

    body = [

        "An authorised reviewer is required.",

        "",

        f"Case ID: {escalation_id}",

        f"Priority: {priority}",

        f"Reviewer Team: {team}",

        "Status: Pending Human Review",

        "",

        "Action Required:",

        "1. Log in to the review dashboard.",

        "2. Open the escalation case.",

        "3. Review the evidence and findings.",

        "4. Submit your reviewer decision.",

        "",
    ]

    if dashboard_url:

        body.extend([

            f"Review Dashboard: {dashboard_url}",

            "",
        ])

    body.extend([

        "After your decision is submitted, "
        "the system will process the review "
        "and prepare the final response.",

        "",

        "For security reasons, sensitive evidence "
        "is not included in this email.",

        "Do not reply with sensitive records.",

        "",

        "Retail Policy Intelligence and "
        "Decision Support System",
    ])

    # ----------------------------------------------
    # 4. Send notification
    # ----------------------------------------------

    try:

        message = EmailMessage()

        message["Subject"] = (

            f"[Retail Compliance] "

            f"{priority} review required: "

            f"{escalation_id}"
        )

        message["From"] = sender

        message["To"] = recipient

        message.set_content(
            "\n".join(body)
        )

        with smtplib.SMTP(

            host,

            int(os.getenv("SMTP_PORT", "587")),

            timeout=12,

        ) as server:

            server.ehlo()

            server.starttls(
                context=ssl.create_default_context()
            )

            server.ehlo()

            server.login(
                username,
                password,
            )

            refused = server.send_message(
                message
            )

            if refused:

                logger.warning(

                    "SMTP | recipient refused | case=%s",

                    escalation_id,
                )

                return False

        logger.info(

            "SMTP | notification submitted | case=%s",

            escalation_id,
        )

        return True

    except (

        OSError,

        smtplib.SMTPException,

        ValueError,

    ) as exc:

        logger.error(

            "SMTP | notification failed | "
            "case=%s | error=%s",

            escalation_id,

            type(exc).__name__,
        )

        return False
from app.security.guardrails import mask_pii


STRUCTURAL_FIELDS = {
    "id",
    "node_id",
    "evidence_id",
    "request_id",
    "session_id",
    "escalation_id",
    "route",
    "retrieval_method",
    "content_type",
    "page_number",
    "score",
    "confidence",
    "faithfulness",
    "retry_count",
    "max_retries",
}


def sanitize(value):

    if isinstance(value, str):
        return mask_pii(value) if value.strip() else value

    if isinstance(value, dict):
        return {
            key: val if key in STRUCTURAL_FIELDS
            and not isinstance(val, (dict, list, tuple))
            else sanitize(val)
            for key, val in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]

    return value
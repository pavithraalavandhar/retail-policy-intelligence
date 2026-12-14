# Observability and Audit Evidence

## Implemented capabilities

The application includes rotating logs, request/workflow logging, optional Langfuse integration and evaluation helpers. Review cases persist supporting evidence and decision summaries. Logging and trace content should be minimized and redacted.

## Local verification procedure

Configure authorized Langfuse credentials in the backend environment, restart the API and submit synthetic RAG, SQL, hybrid, retry and human-review cases. Inspect the execution records and corresponding traces where available. Verify request correlation, route, quality scores, risk decision, retry count and final disposition. Capture sanitized screenshots or exports only after observing actual results.

## Dashboard plan

Track request volume, errors, route distribution, per-node duration, P50/P95 latency, quality and evidence sufficiency, escalation outcomes, retry violations and provider usage/cost. Define alert thresholds with the service owner. Not all proposed metrics are currently collected automatically.

## Evidence status

Dashboard screenshots, live trace verification, cost measurements and operational alert evidence are pending. Store approved sanitized evidence alongside this document; do not include raw prompts containing personal information, tokens, credentials or confidential records. See [SLO report](SLO_REPORT.md).

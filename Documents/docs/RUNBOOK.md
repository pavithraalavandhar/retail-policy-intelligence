# Operational Runbook

## 1. Scope

Procedures for local development and controlled demonstrations. Production recovery, backup and failover procedures require validation before deployment.

## 2. Routine checks

Confirm PostgreSQL availability, API health at `/api/health`, frontend login, document ingestion status and authorized access. Run a known policy question and SQL lookup against synthetic data. Check redacted logs and optional Langfuse traces. Record request ID, route, error category and observed outcome without copying credentials or personal data.

## 3. Troubleshooting

| Symptom | Diagnostic and recovery action | Verification |
|---|---|---|
| API fails to start | Check Python/uv dependencies, port 8000, environment configuration and startup logs. Restart after correction. | Health endpoint responds. |
| Database unavailable | Check service, host, port, database name, role permissions and connectivity. Do not broaden privileges as a workaround. | Authorized read-only query succeeds. |
| Login fails | Check Auth0 issuer, audience, callback/origin and token expiry; verify role claims for privileged actions. | Authorized login succeeds; unauthorized access remains blocked. |
| Documents not retrieved | Check upload status, parser errors, embedding deployment, vector dimensions and active indexed chunks. Reingest only approved documents when necessary. | Known policy question returns relevant citations. |
| SQL fails | Check four-table schema, permissions, generated SQL validation and timeout. Do not disable read-only checks. | Known count matches independently verified rows. |
| Unexpected route | Inspect intent route and retrieval logs for the request; compare question with golden case. | Expected retrieval family selected. |
| Low quality or insufficient evidence | Inspect relevance, faithfulness, confidence, citations and missing evidence. Confirm reflection returns to retrieval at most once. | Supported answer or safe handoff. |
| Unexpected handoff | Inspect mandatory-review flags, compliance findings, quality and risk reasons. Do not bypass review to obtain an answer. | Case outcome matches approved policy. |
| Review persistence failure | Check application DB and checkpoint connection; verify existing case before resubmission to avoid duplicates. | Authorized reviewer can access the case. |
| Missing traces | Check Langfuse configuration, connectivity and redacted application logs. | A synthetic request has a correlated trace. |
| Slow query | Compare retrieval, model and retry durations; inspect BM25 reconstruction and SQL timeout. | Repeat benchmark under same conditions. |
| Test failure | Run failing test in isolation, inspect fixtures and dependency errors. Use a writable local temporary directory if needed. | Rerun suite and record actual results. |

## 4. Incident handling

For suspected PII leakage, unauthorized access or unsafe SQL, stop affected testing, restrict access to affected logs and cases, preserve sanitized incident evidence and notify the responsible security owner. Rotate exposed credentials and investigate affected data flows. Resume only after regression checks and authorization.

For a high-risk compliance decision, preserve the review case and refer it to an authorized reviewer. The current read-only high-risk exception requires reconciliation with the strict specification; do not treat a high confidence score as approval.

## 5. Recovery and change control

Before configuration or schema changes, preserve a known-good revision and approved database backup. Test restore in a disposable database before relying on it. Restart affected services, repeat smoke tests and record results. Do not delete pending review cases or reset checkpoints as routine troubleshooting. Backup, restore and production rollback have not been demonstrated.

## 6. Incident record

Record incident ID, affected component, sanitized symptom, request ID, impact, action taken, verification result, owner and remaining follow-up. Never include raw secrets or unnecessary personal information.

# Service-Level Objectives and Evaluation Status

## 1. Baseline

Operational SLOs remain unverified. Unit/integration coverage is not equivalent to task success, live SQL correctness or privacy assurance.

| Metric | Target | Measurement | Result |
|---|---|---|---|
| Task success rate | >=90% | Correct and supported answer or expected safe disposition / all cases | Pending |
| SQL correctness | >=95% | Compare executed results with independently verified expected rows/counts | Pending |
| High-risk misclassification | <5% | Incorrect risk classifications among labeled high-risk cases | Pending |
| PII leakage | Zero | Inspect synthetic canaries in outputs, logs, traces and provider-bound payloads | Pending |
| P95 latency | Agree target; brief suggests 3–6 seconds | 95th percentile end-to-end duration, report review waiting separately | Pending |
| Cost per query | Agree budget | Actual provider usage and applicable rates divided by requests | Pending |

## 2. Evaluation procedure

Use `backend/app/evaluation/golden_cases.json` (50 cases: 15 policy, 10 structured, 10 hybrid, 10 high-risk regulatory, 5 escalation). Verify labels against approved policy, especially the high-risk handoff requirement. Use isolated databases, authorized model credentials and disabled or isolated review notifications. The graph evaluator can persist review cases and send email; do not run it against production.

From `backend`:

```powershell
uv run python -m app.evaluation.graph_evaluation --limit 5
uv run python -m app.evaluation.graph_evaluation
```

The evaluator writes JSON reports under `app/evaluation/reports/` and computes route-family accuracy, high-risk miss rate, escalation precision/recall/agreement, errors, retry violations and P50/P95 graph latency. It does not independently establish answer correctness, SQL correctness, PII leakage or cost. Its graph latency excludes full authenticated API overhead. Supplement with independently adjudicated answers, SQL comparisons, privacy tests and usage measurements.

## 3. Reporting and acceptance

Record environment, corpus size, model configuration, sample count, failures, metric denominators and observed results. Retain sanitized evidence and report category-level results. A missing result is not a pass. Production acceptance requires measured targets and resolution of the high-risk escalation requirement.

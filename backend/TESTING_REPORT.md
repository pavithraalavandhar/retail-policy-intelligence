# Backend Testing Report

**Execution date:** 2 December 2026  
**Environment:** Windows, Python 3.13.13, pytest 9.2.0, pytest-cov 7.1.0  
**Command:** `uv run pytest tests -v -rs --cov=app --cov-report=term-missing --cov-report=html`

## Results

| Measure | Previous baseline | Current run |
|---|---:|---:|
| Collected tests | 108 | 198 |
| Passed | 107 | 197 |
| Failed | 0 | 0 |
| Skipped | 1 | 1 |
| Overall backend coverage | 47% | **80%** |

Current run completed successfully. The 80% whole-application target was reached with branch coverage enabled and no application files excluded. The database test skip is `TEST_DATABASE_URL is unset; isolated PostgreSQL test database not configured`; the remaining database safety test ran. No production database was contacted.

## Coverage by module

The baseline provided a 47% aggregate. The prior percentages in the priority-module table are the supplied baseline values; other current percentages below are directly from this run's coverage output, with no baseline comparison available.

| Module | Previous | Current | Change | Remaining uncovered areas (representative) |
|---|---:|---:|---:|---|
| `app/retrieval/evidence_answer.py` | 11% | 82% | +71 pp | Error/alternate response and evaluator branches |
| `app/graph/agent_graph.py` | 53% | 81% | +28 pp | Resume and less common graph lifecycle branches |
| `app/graph/escalation_store.py` | 11% | 96% | +85 pp | Rare database result/error paths |
| `app/agent/escalation_agent.py` | 58% | 85% | +27 pp | Reviewer packet generation and rare persistence branches |
| `app/retrieval/rag_retriever.py` | 24% | 88% | +64 pp | A few fallback/error branches |
| `app/retrieval/hybrid_retriever.py` | 23% | 100% | +77 pp | None reported |
| `app/retrieval/sql_retriever.py` | 51% | 68% | +17 pp | Database/error/fallback execution paths (lines 387–466) |
| `app/observability.py` | 36% | 60% | +24 pp | Optional tracing integrations and lifecycle branches (lines 613–696) |
| `app/security/guardrails.py` | 66% | 69% | +3 pp | Less common classifier, fallback and output-validation paths |
| `app/agent/followup_rewriter.py` | 0% | 92% | +92 pp | Invalid/error response branch (lines 32–34) |
| `app/ingestion/ingestion_service.py` | 86% | Less common cleanup/indexing branches |
| `app/ingestion/section_chunking.py` | 84% | Heading/metadata edge paths |
| `app/ingestion/table_parser.py` | 92% | Malformed/alternate table paths |
| `app/ingestion/image_parser.py` | 60% | Vision response parsing and error paths |
| `app/api/documents.py` | 58% | Document listing/detail and upload success/storage paths |
| `app/api/reviews.py` | 80% | Notification and authorization edge paths |
| `app/api/sessions.py` | 100% | None reported |
| `app/api/evaluation.py` | 100% | None reported |
| `app/evaluation/graph_evaluation.py` | 91% | CLI input/error branches |
| `app/evaluation/retrieval_evaluation.py` | 78% | Additional case families and report/error paths |
| `app/database/sql_connection.py` | 100% | None reported |
| `app/notifications/email.py` | 87% | Provider failure and optional-recipient paths |
| `app/llm.py` | 55% | Structured prediction and provider error paths |
| `app/config.py` | 99% | One alternate settings branch |
| `app/security/auth.py` | 78% | Missing/invalid claim and role branches |

Other notable current figures: intent agent 84%, retrieval agent 83%, compliance agent 85%, reflection agent 82%, risk agent 92%, response composer 87%, quality evaluator 99%, and graph escalation store 96%.

## What was added and exercised

- Real `evidence_answer.py` behavior for sufficient evidence/quality pass, high-confidence insufficient evidence, missing policy evidence, invalid SQL evidence, valid zero-row SQL, empty drafts, independent quality-evaluation failures, and successful/unsuccessful retry attempts. Tests assert quality evaluation on each usable attempt.
- Compiled graph and actual internal agent execution for retry and handoff flows, with external model, retrieval, notification and persistence boundaries controlled. Retry tests verify invocation counts, execution order, one retry and final response metadata.
- Escalation persistence validation and review decisions using a transactional fake DB boundary; API sessions, document/review/evaluation endpoints; retrieval and graph evaluation helpers.
- Document parsing, section chunking, Markdown table parsing, image parsing, ingestion workflow cleanup and duplicate/content validation.
- Authentication, configuration, database engine setup, email and LLM wrappers, and observability.

New test files added for this coverage expansion:

- `tests/unit/test_api_support.py`
- `tests/unit/test_escalation_store.py`
- `tests/unit/test_evaluation_reports.py`
- `tests/unit/test_followup_rewriter.py`
- `tests/unit/test_graph_lifecycle.py`
- `tests/unit/test_ingestion_components.py`
- `tests/unit/test_ingestion_workflow.py`
- `tests/unit/test_observability.py`
- `tests/unit/test_platform_services.py`
- `tests/unit/test_retrieval_components.py`

Existing test file extended: `tests/unit/test_escalation_agent.py` adds duplicate-case reuse and human-review validation coverage.

The complete suite also includes the previously created API and compiled-graph integration coverage. The successful retry test invokes intent once, retrieval twice, quality evaluation twice, compliance twice, reflection once and risk once; escalation is not invoked. The unsuccessful retry takes the review path after the second failed validation and stops without another retry.

## Remaining gaps, limitations and warnings

- Coverage is 80% overall, while escalation agent (58%), document API (58%), observability (60%), image parser (60%), SQL retriever (68%), guardrails (69%) and LLM wrappers (55%) remain below 80%. Some untested branches rely on real provider or PostgreSQL behavior; the tests avoid unsafe external services.
- The dedicated PostgreSQL integration test remains skipped because `TEST_DATABASE_URL` is not set. Configure a disposable isolated test database to verify real SQL transactions and retrieval behavior.
- Live LLM, embedding/vector database, email provider and Langfuse services were not contacted. Their integrations are validated at controlled boundaries only.
- No confirmed application defect was identified. The reported coverage gaps are unverified behavior, not evidence of a bug.
- The run emitted 169 warnings, with no failures: dependency deprecations from Typer/Click and the `llama-parse`/`llama-cloud-services` SDKs, plus Guardrails telemetry/deprecation and event-loop fallback warnings. The additional human-review tests trigger Guardrails telemetry warnings. These are dependency/runtime warnings and did not affect test outcomes.

HTML coverage output: [`htmlcov/index.html`](htmlcov/index.html).

No production source code, prompts, scoring thresholds, retrieval routing, reflection logic or golden cases were modified for this expansion.

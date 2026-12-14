# Retail Policy Intelligence & Decision Support System
## Agent Workflow and Orchestration

This document describes the LangGraph workflow, including conditional agent execution and bounded recovery.

## 1. Workflow diagram

```mermaid
flowchart TD
    U[Authenticated user request] --> G{API input guardrails}
    G -->|Rejected| X[API rejection response]
    G -->|Accepted| I[Intent classification: once]
    I -->|Rejected / invalid plan / error| F[Response composer + output validation]
    I -->|RAG / SQL / hybrid plan| R[Retrieval agent]
    R --> Q[Grounded draft + quality evaluation if evidence usable]
    Q --> D{Initial low-risk fast path eligible?}
    D -->|Yes| F
    D -->|No or retry| C[Compliance validation]
    C --> J{Retry already used?}
    J -->|Yes| K[Risk assessment]
    J -->|No| M{Mandatory human review?}
    M -->|Yes| E[Escalation manager]
    M -->|No| P{Compliance and quality passed?}
    P -->|Yes| K
    P -->|No| L[Reflection / revised plan]
    L -->|Accepted retry: count = 1| R
    L -->|No accepted retry| K
    K -->|Review required or not explicitly false| E
    K -->|Review not required| F
    E --> H[Persist case and interrupt for human review]
    H -->|Pending| W[Pending human review response]
    H -->|Authorized decision resumes graph| F
    F --> Z[Final client response]
```

Quality evaluation is part of the retrieval node, not a separately registered graph node. The diagram expands it for clarity. Edited human responses undergo additional validation within the human-review wrapper before composition.

## 2. Agent and tool responsibilities

| Component | Responsibility | Implementation / tools |
|---|---|---|
| Intent Classification Agent | Resolve context, classify input, select route and preliminary risk | `intent_agent.py`: `classify_intent`, structured model output, `check_input` |
| Retrieval Agent | Execute selected retrieval plan, sanitize evidence, draft and evaluate | `retrieval_agent.py`: `fusion_search`, `sql_search`, `hybrid_search`, `assess_and_draft` |
| Compliance Validation Agent | Check evidence-backed business policy application and mandatory review requirements | `compliance_agent.py`: `compliance_node` |
| Reflection Agent | Analyze failed validation, propose and validate a revised plan | `reflection_agent.py`: `reflection_node` |
| Risk Assessment Agent | Assess business risk and determine final review requirement | `risk_agent.py`: `risk_node`, structured model verdict |
| Escalation Manager | Build review brief and evidence packet, persist case and notify | `escalation_agent.py`: `escalation_manager_node`, escalation store, email integration |
| Human Review | Interrupt and resume using authorized human decision | `escalation_agent.py`: `human_review_node`; LangGraph interrupt/resume |
| Response Composer | Format validated, rejected, unverified or reviewed outcomes | `response_composer.py`: `compose_node`; graph output validation |

All agent files are under `backend/app/agent/`. The retrieval functions are callable internal tools used by the retrieval agent; graph nodes are orchestration units, not themselves evidence of MCP or model-native tool calling.

## 3. Plan–Reason–Act mapping

| Stage | Existing implementation |
|---|---|
| Plan | Intent classification creates `current_plan` with route, document question, SQL question and reason. |
| Act | Retrieval executes the selected functions and obtains grounded evidence and draft. |
| Reason / validate | Independent quality assessment and conditional compliance/risk checks evaluate the result. |
| Reflect / replan | Reflection analyzes failures and may revise the plan once, returning directly to retrieval. |
| Respond / hand off | Compose a supported answer or interrupt for authorized review. |

This is a mapping of existing behavior, not a claim that a separately named planner agent or formal Plan–Reason–Act interface exists.

## 4. Retrieval routes

| Route | Function | Example question (illustrative) |
|---|---|---|
| `rag` | `fusion_search(document_question, top_k)` | What are the requirements of GDPR Article 32? |
| `sql` | `sql_search(sql_question)` | How many vendors are approved? |
| `hybrid` | `hybrid_search(document_question, sql_question, top_k)` | Which high-risk vendors have unresolved audit findings, and what does supplier policy require? |

Hybrid retrieval runs document and SQL branches concurrently. The initial default `top_k` is 5. Route examples are intended test inputs, not verified model-routing outcomes. There is no web retrieval route in the reviewed graph.

## 5. Exact conditional routing rules

The source of truth is `backend/app/graph/agent_graph.py`.

| Decision function | Condition | Destination |
|---|---|---|
| `after_intent` | Routing error, input not allowed, or route outside RAG/SQL/hybrid | Compose |
| `after_intent` | Otherwise | Retrieval |
| `after_retrieval` | `retry_count >= 1` | Compliance |
| `after_retrieval` | Initial attempt; quality passed, evidence sufficient, preliminary risk low, no mandatory review and no current routing/retrieval/SQL/assessment errors | Compose |
| `after_retrieval` | Otherwise | Compliance |
| `after_compliance` | Retry already used | Risk |
| `after_compliance` | Initial mandatory human review | Escalation |
| `after_compliance` | Compliance passed and quality passed | Risk |
| `after_compliance` | Otherwise on initial attempt | Reflection |
| `after_reflection` | Retry count 1 and compliance pending | Retrieval |
| `after_reflection` | Otherwise | Risk |
| `after_risk` | `needs_human_review` is not explicitly false | Escalation |
| `after_risk` | `needs_human_review` is false | Compose |

**Important:** Compliance and risk are conditional, not mandatory for every query. Initial mandatory compliance escalation bypasses the separate risk node. The graph records high risk and review reasons for this mandatory path.

## 6. Evidence quality and compliance

`assess_and_draft` prepares evidence, generates a grounded draft and obtains independent quality estimates (relevance, faithfulness and confidence). Threshold comparisons and evidence sufficiency influence routing. Scores are estimates of answer quality, not permission to perform an action. High scores do not override insufficient evidence.

If retrieval is incomplete or returns an error, the retrieval node marks quality as failed and may skip drafting and scoring. A failed evidence assessment also produces a failed quality state. Compliance reuses available evidence and quality information to assess policy application and review requirements. It does not simply duplicate the quality judge.

## 7. Reflection and retry contract

- Intent classification executes once per accepted graph invocation.
- Initial `retry_count` is 0. Reflection can propose one accepted revised plan and increment the count to 1.
- The graph accepts the retry only when the original count is 0, the revised count is 1, compliance is pending and a revised plan exists.
- Before retrying, clear previous documents, SQL result, draft, quality scores and current attempt errors. Preserve applicable mandatory review findings and historical plan/error records.
- Execute retrieval directly; do not return to intent classification. Recalculate evidence and quality when usable retrieval results are available.
- After retry, always route through compliance and then risk. No second reflection/retrieval retry is permitted.
- If no useful revised plan is accepted, route to risk with failed compliance.

## 8. Risk assessment and human review

The risk agent reuses current quality, compliance and evidence decisions. Unresolved errors, insufficient evidence, failed quality or compliance, mandatory review and the structured business-risk verdict can require escalation. The reviewed implementation distinguishes a risky action from an informational question about a high-risk topic.

**Specification gap:** The project specification requires high-risk escalation literally. The current implementation can allow a validated read-only high-risk question without human review. This document records that behavior rather than silently changing it. A formal policy decision and corresponding tests are required.

Escalation creates a persisted review packet containing the question, available evidence, bounded SQL results, findings and review rationale. The graph interrupts at human review and returns a pending status. An authorized reviewer can approve, reject or edit the response. Edited answers are sanitized and independently quality-checked, then checked for compliance before composition. Reviewer approval concerns the response, not execution of a business transaction. Complete conversation and event-trace transfer remains an open requirement.

## 9. Shared graph state

| State group | Representative fields |
|---|---|
| Request | `request_id`, `session_id`, `user_id`, `user_roles`, `query`, `history` |
| Intent | `input_status`, `current_plan`, `route`, `preliminary_risk`, `routing_error` |
| Evidence | `documents`, `sql`, `draft_answer`, `effective_retrieval_route`, `retrieval_error`, `sql_error` |
| Quality | `quality_scores`, `evidence_sufficient`, `quality_review_reasons`, `assessment_error` |
| Compliance | `assessment`, `compliance_status` |
| Reflection | `reflection_analysis`, `retry_count`, `plan_history` |
| Risk | `risk_assessment`, `needs_human_review`, `review_reasons` |
| Review | `escalation`, `review_decision` |
| Output and audit | `final_response`, `node_errors`, `trace` |

`AgentState` is defined in `backend/app/graph/state.py`. Plan history and node errors use additive reducers; historical errors do not necessarily indicate current-attempt failure.

## 10. Expected workflow verification scenarios

| Scenario / precondition | Expected graph path |
|---|---|
| Low-risk query, sufficient evidence, passed quality, no mandatory review or errors | Intent → Retrieval → Compose |
| Non-fast-path query, compliance and quality pass, no mandatory review | Intent → Retrieval → Compliance → Risk → Compose or Escalation |
| Initial compliance mandates review | Intent → Retrieval → Compliance → Escalation → Human review |
| Initial validation fails; revised plan accepted; retry succeeds | Intent → Retrieval → Compliance → Reflection → Retrieval → Compliance → Risk → Compose or Escalation |
| Retry fails or evidence remains insufficient | Same retry path → Risk → Escalation |
| No accepted revised plan | Intent → Retrieval → Compliance → Reflection → Risk → Escalation if unresolved |
| Semantic input rejected | Intent → Compose (no retrieval) |
| Authorized reviewer edits answer | Resume human review → edited-answer quality/compliance validation → Compose |

These are source-derived expected paths, not recorded live test results. Validate against the compiled graph and capture traces for each case. The eight mandatory high-risk scenarios should be tested separately: restricted jurisdiction transfer, legal-hold deletion, critical vendor override, overseas supplier hospitality, overdue audit findings, conflicting policy clauses, onboarding with unresolved findings and high-severity closure without resolution evidence. Record input acceptance, actual route, executed nodes, quality scores, retry count, final risk, review decision and expected/observed outcome.

## 11. Observability and acceptance evidence

Graph nodes are wrapped with named tracing and next-step metadata. Logs and optional Langfuse traces support request correlation; pending review responses include available quality scores, evidence sufficiency, retry count, route and risk. Capture representative successful RAG, SQL and hybrid traces, retry recovery and human-review interruption/resumption. Keep secrets and PII out of exported evidence.

The checked-in testing report and golden cases provide a starting point. Live TSR, SQL correctness, latency, cost, privacy and high-risk misclassification results remain unverified in this documentation exercise.

## 12. Source references

- `backend/app/graph/agent_graph.py`: `after_intent`, `after_retrieval`, `after_compliance`, `reflect`, `after_reflection`, `after_risk`, graph compilation and resume.
- `backend/app/graph/state.py`: shared state and reducers.
- `backend/app/agent/`: agent implementations and review behavior.
- `backend/app/retrieval/evidence_answer.py` and `app/evaluation/quality.py`: evidence drafting and quality evaluation.
- `backend/app/evaluation/golden_cases.json` and `backend/TESTING_REPORT.md`: evaluation and reported test evidence.
- [ARCHITECTURE.md](ARCHITECTURE.md): logical architecture and security boundaries.

No application source changes are required to add this document.

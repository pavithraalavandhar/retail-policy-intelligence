# Retail Policy Intelligence & Decision Support System
## System Architecture

This document describes the implemented system architecture and identifies remaining operational requirements.

## 1. Purpose and scope

The system supports retail policy and compliance decisions by combining unstructured policy evidence with structured vendor, audit, retention and compliance records. It provides grounded answers, citations, quality estimates and risk-aware human review. It does not grant binding approvals or execute business changes on behalf of users.

## 2. Logical architecture

```mermaid
flowchart TD
    U[Business user / authorized reviewer] --> UI[React TypeScript client]
    UI --> API[FastAPI API]
    ID[Auth0 OIDC] --> UI
    ID --> API
    API --> G[Input guardrails]
    G --> O[LangGraph orchestration]
    O --> I[Intent classification]
    O --> R[Retrieval agent]
    R --> D[RAG: semantic + BM25 + RRF]
    R --> S[Guarded NL2SQL]
    D --> V[(PostgreSQL pgvector)]
    S --> B[(Business SQL tables)]
    R --> Q[Grounded drafting and quality evaluation]
    O --> C[Compliance / reflection / risk]
    O --> H[Escalation and human review]
    O --> F[Response composer and output guardrails]
    F --> API
    API --> A[(Application persistence)]
    O --> P[(PostgreSQL checkpoints)]
    H --> A
    H --> N[Email notification integration]
    API --> ING[Document ingestion]
    ING --> V
    L[Azure OpenAI model and embedding services] --- I
    L --- D
    L --- S
    L --- Q
    L --- C
    O -. traces .-> OBS[Optional Langfuse and local logs]
```

The database boxes represent logical responsibilities, not a claim that separate physical database servers are deployed. The detailed conditional control flow is documented in [AGENT_WORKFLOW.md](AGENT_WORKFLOW.md).

## 3. Technology stack and component map

| Layer | Technology / responsibility | Source location |
|---|---|---|
| Presentation | React, TypeScript, Vite; chat, sessions, document administration, review queue, execution progress | `frontend/src/` |
| Identity | Auth0/OIDC, server-side JWT verification and role checks | `backend/app/security/auth.py`, `api/deps.py` |
| API | FastAPI; query, session, document, review, evaluation, health and auth endpoints | `backend/app/main.py`, `app/api/` |
| Orchestration | LangGraph StateGraph, conditional edges and durable interruption/resume | `app/graph/agent_graph.py`, `state.py` |
| Agents | Structured intent, compliance, risk, reflection and escalation; retrieval and response composition | `app/agent/` |
| Model access | Azure OpenAI, LlamaIndex and LangChain model interfaces | `app/llm.py`, `app/config.py` |
| Document retrieval | LlamaIndex, pgvector, BM25 and reciprocal rank fusion (RRF) | `app/retrieval/rag_retriever.py` |
| Structured retrieval | Natural-language SQL generation, SQLGlot validation, SQLAlchemy database access | `app/retrieval/sql_retriever.py`, `app/database/sql_connection.py` |
| Hybrid retrieval | Concurrent document and SQL retrieval | `app/retrieval/hybrid_retriever.py` |
| Ingestion | PDF parsing, section chunking, table/image processing, vector storage | `app/ingestion/` |
| Persistence | PostgreSQL application records, escalation cases and graph checkpoints | `app/database/app_store.py`, `app/graph/escalation_store.py`, `agent_graph.py` |
| Evaluation | Evidence assessment, independent quality scoring, graph/retrieval evaluation | `app/retrieval/evidence_answer.py`, `app/evaluation/` |
| Observability | Request-correlated logs and optional Langfuse traces | `app/logging_setup.py`, `app/observability.py` |

Backend paths beginning with `app/` are relative to `backend/`.

## 4. Data architecture

### 4.1 Unstructured policy evidence

The bundled `Documents/` directory contains seven policy/regulatory PDFs. Ingestion parses documents, extracts supported text/table/image content, chunks content and stores embeddings and metadata. Query-time retrieval combines semantic similarity with keyword retrieval and rank fusion. Retrieved excerpts and source identifiers support grounded drafting and citations. Indexing is separate from normal query execution.

### 4.2 Structured compliance evidence

| Business table | Purpose |
|---|---|
| `vendors` | Supplier status, approval and risk information |
| `audit_logs` | Audit findings, severity and remediation |
| `retention_records` | Data retention and legal-hold information |
| `compliance_reviews` | Compliance review records and status |

The SQL retriever generates a candidate statement, validates it against permitted syntax, tables and functions, and executes a read-only query. The reviewed implementation includes a five-second statement timeout and a 100-row cap. These limits do not establish an end-to-end latency SLO. The business schema and starter records must be provisioned separately; their presence in a live database has not been verified here.

### 4.3 Application and workflow persistence

Application persistence supports session ownership/history, evaluation records and review cases. The graph uses a PostgreSQL `PostgresSaver` with a connection pool and request-specific thread identifier. `LANGGRAPH_CHECKPOINT_DSN` is required for durable graph initialization. Review decisions resume the interrupted graph rather than restarting intent classification.

## 5. Request lifecycle

1. The authenticated client submits a question with session context.
2. API input protection and intent classification determine whether the request is allowed and select RAG, SQL or hybrid retrieval.
3. Retrieval obtains evidence, drafts an answer and evaluates relevance, faithfulness, confidence and evidence sufficiency when usable evidence exists.
4. The graph selects direct composition for qualifying low-risk results or compliance validation for other accepted results.
5. Compliance may require immediate human review, pass to risk assessment or initiate bounded reflection. Reflection can revise retrieval once.
6. Risk assessment determines whether unresolved validation or business risk requires authorized review.
7. The response composer and output guardrails prepare the client response; pending review is returned when execution is interrupted.

## 6. Security and trust boundaries

- Identity and authorization: verified JWT claims, owner-scoped sessions, administrator document/evaluation permissions and reviewer/team authorization.
- Input boundary: rule-based and semantic checks, protection of rewritten questions, and PII masking where implemented.
- Retrieval boundary: treat evidence as data rather than instructions; validate SQL and use read-only business-data access.
- Output boundary: sanitize responses, validate citations and mask PII; do not treat model scores as approval authority.
- Human review boundary: persist review context and require authorized reviewer decisions before resumption.
- Configuration: keep real credentials outside version control; use environment variables and sanitized configuration examples. Credential rotation and secret cleanup require verification.

These controls reduce risk but do not establish zero PII leakage or production-grade isolation. Logs, provider calls, database records and reviewer packets require live privacy validation and access/retention policies.

## 7. Reliability, observability and scaling

The architecture uses bounded reflection, cached model/database clients, SQL limits, concurrent hybrid retrieval and durable checkpoints. Request identifiers correlate logs and graph execution; optional Langfuse integration records traces and quality scores. Review packets contain bounded evidence and rationale, not a proven complete transcript of every event.

Known scaling limitation: the reviewed RAG getter rebuilds the BM25/fusion retriever over active chunks per request. Benchmark this behavior before introducing cache invalidation or incremental refresh. Provider reliability, concurrent load, backup/restore and dependency recovery are not established by static inspection.

## 8. Requirement alignment and open gaps

| Area | Current evidence / limitation |
|---|---|
| RAG, SQL, hybrid and multi-agent orchestration | Implemented in source |
| Human review | Durable interruption and resumption implemented; full context transfer not proven |
| High-risk policy | Validated read-only high-risk requests may avoid review; literal specification requires high-risk escalation. Resolve with project owner before claiming compliance. |
| External tools | Internal Python retrieval functions and provider integrations exist; no MCP integration identified |
| SLOs | TSR >=90%, SQL correctness >=95%, high-risk misclassification <5%, zero PII leakage, defined P95 and cost budget require measured evidence |
| Deployment | Logical architecture documented here; physical deployment topology, runbook, recovery and live integration validation remain open |

## 9. Verification references

- `backend/app/graph/agent_graph.py` and `state.py`: graph and state contracts.
- `backend/app/retrieval/` and `app/security/`: retrieval and safety boundaries.
- `backend/TESTING_REPORT.md`: reported test evidence, not live SLO evidence.
- `backend/app/evaluation/golden_cases.json`: labeled evaluation cases.

This document satisfies the logical architecture documentation deliverable; it does not independently certify production readiness.

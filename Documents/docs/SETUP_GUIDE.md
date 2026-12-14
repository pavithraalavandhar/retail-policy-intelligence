# Local Setup Guide

## 1. Prerequisites

Install Python 3.13 or later, uv, a Node.js version supported by the project's Vite version, npm, PostgreSQL with pgvector, and obtain authorized Azure OpenAI and Auth0 configurations. Use an isolated development database and synthetic records.

## 2. Backend setup

From the project root:

```powershell
cd backend
uv sync
```

Create `backend/.env` from the sanitized `.env.example` if available. Never commit real credentials. Verify that the example includes the following configuration names used by the application.

| Configuration | Variables |
|---|---|
| Database | DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD, SQL_DB_NAME |
| Ingestion and persistence | DB_INGEST_USER, DB_INGEST_PASSWORD, APP_DB_USER, APP_DB_PASSWORD, DB_TABLE_NAME, LANGGRAPH_CHECKPOINT_DSN |
| Azure | AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_API_VERSION, AZURE_OPENAI_DEPLOYMENT, AZURE_OPENAI_LLM_DEPLOYMENT, AZURE_OPENAI_LLM_API_VERSION |
| Authentication | JWT_ISSUER, JWT_AUDIENCE, JWT_ROLES_CLAIM (or supported Auth0 equivalents) |
| Optional services | LLAMA_CLOUD_API_KEY, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, SMTP_HOST, SMTP_PORT, SMTP_USERNAME, SMTP_PASSWORD |

Use actual deployment names and authorized service credentials locally. The configured embedding deployment must produce the expected 1536 dimensions. Separate read-only business access from ingestion and application writes. Do not use administrator credentials for query execution.

## 3. Database preparation

Create the configured development databases and roles, enable pgvector in the vector database, and provision the four business tables (`vendors`, `audit_logs`, `retention_records`, `compliance_reviews`) using the capstone dataset specification. Validate schema and starter rows before querying. The synthetic generator is not a substitute for a verified schema migration; inspect its target and write behavior before running it. Do not run it against an existing production database.

## 4. Start backend

```powershell
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Check `http://127.0.0.1:8000/api/health` and `http://127.0.0.1:8000/docs`. The health endpoint confirms API responsiveness, not dependency health.

## 5. Frontend setup

In a separate terminal from the project root:

```powershell
cd frontend
Copy-Item .env.example .env
npm install
npm run dev
```

Set `VITE_AUTH0_DOMAIN`, `VITE_AUTH0_CLIENT_ID`, `VITE_AUTH0_AUDIENCE` and `VITE_BACKEND_URL` in the frontend environment. Configure Auth0 callback, logout and web origins for `http://localhost:5173`. Match the backend issuer and audience and configure authorized roles. Never place confidential client secrets in Vite variables. Open the URL printed by Vite. For separate origins, configure `FRONTEND_ORIGINS` on the backend.

## 6. Ingestion and smoke checks

Sign in as an authorized document administrator, upload the seven approved PDFs through Documents, and check ingestion status before querying. Test a policy question, a structured count, a hybrid question and a safe synthetic review case. Confirm citations, route, risk and review status as applicable. See [Agent workflow](AGENT_WORKFLOW.md).

## 7. Tests

From `backend`:

```powershell
uv run pytest tests -v --cov=app --cov-branch --cov-report=term-missing
```

From `frontend`, run `npm run lint` and `npm run build`. These are validation commands, not claims of successful execution. See [Runbook](RUNBOOK.md) for failures.

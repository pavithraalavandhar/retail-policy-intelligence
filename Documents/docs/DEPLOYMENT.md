# Deployment Plan

## Status

Proposed deployment procedure only. The application is used locally; hosted deployment and production readiness have not been verified.

## Target topology

Serve the built React frontend over HTTPS and route API requests to FastAPI. Use a private PostgreSQL/pgvector instance, durable application and checkpoint storage, authorized Azure OpenAI services and Auth0 authentication. Optional Langfuse and email integrations require approved network access and privacy controls.

## Deployment sequence

1. Select hosting, data residency, network boundaries and service owners.
2. Provision isolated databases, least-privilege roles, pgvector and versioned business schema/seed migrations. Validate backups and restore.
3. Provision backend secrets through the hosting environment; configure issuer, audience, role claims and allowed origins. Never bundle `.env` files.
4. Install backend dependencies using uv and configure the service entry point `app.main:app` with the platform's process manager and private network binding.
5. Configure frontend public environment variables and run `npm install` and `npm run build`; publish the generated `dist` directory with SPA routing and API proxy or approved API origin.
6. Configure HTTPS, Auth0 hosted callback/logout origins, access logging, request limits and dependency monitoring.
7. Ingest approved policy documents, validate schema, run authentication and retrieval smoke tests and test reviewer authorization.
8. Run golden-case evaluation, privacy checks and load tests. Require sign-off on high-risk escalation behavior and SLOs before production use.

## Rollback and acceptance

Retain the previous application revision and compatible database backup. Rehearse rollback and restore in staging; preserve review cases and checkpoints. Do not declare deployment complete until hosted access, dependencies, security, recovery and evaluation results are verified. See [Runbook](RUNBOOK.md) and [SLO report](SLO_REPORT.md).

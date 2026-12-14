# Retail Policy Intelligence frontend

The React client uses Auth0 for sign-in and the FastAPI API for user identity, conversation sessions, history, and policy queries.

## Local setup

1. Copy `.env.example` to `.env` and set the Auth0 SPA domain, client ID, and API audience.
2. In the Auth0 application, allow the local frontend origin as a callback, logout URL, and web origin (normally `http://localhost:5173`). The API audience must match backend `JWT_AUDIENCE` or `AUTH0_AUDIENCE`; the issuer must match `JWT_ISSUER` (or `AUTH0_DOMAIN`).
3. Start the backend on port 8000, then run `npm install` and `npm run dev` here. The Vite proxy forwards `/api` to the backend. Set `VITE_BACKEND_URL` if the backend uses another URL.
4. For a separately hosted frontend, set backend `FRONTEND_ORIGINS` to a comma-separated list of allowed frontend origins.

The client calls `GET/POST /api/sessions`, `GET /api/sessions/{session_id}/messages`, and `POST /api/query`. The backend validates each bearer token; the frontend does not send role claims or use the unrelated `/chat` endpoints from the design reference.

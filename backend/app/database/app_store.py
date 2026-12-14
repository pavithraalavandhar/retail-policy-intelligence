"""Application metadata storage.

Stores:
- Document metadata
- Conversation sessions
- Conversation messages
- Evaluation results
- Human review escalation cases

Application database credentials are read directly
from environment variables.
"""

import os

from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

from app.config import get_settings


# --------------------------------------------------
# 1. Application database engine
# --------------------------------------------------

@lru_cache(maxsize=1)
def app_engine():

    s = get_settings()

    user = os.getenv("APP_DB_USER") or os.getenv("DB_USER")

    password = (
        os.getenv("APP_DB_PASSWORD")
        or os.getenv("DB_PASSWORD")
    )

    if not user or not password:

        raise RuntimeError(
            "Set APP_DB_USER and APP_DB_PASSWORD "
            "for application metadata writes"
        )

    return create_engine(

        URL.create(
            "postgresql+psycopg2",
            username=user,
            password=password,
            host=s.db_host,
            port=s.db_port,
            database=s.db_name,
        ),

        pool_pre_ping=True,

        pool_size=5,

        max_overflow=5,
    )


# --------------------------------------------------
# 2. Atomic transaction helper
# --------------------------------------------------

@contextmanager
def tx():

    """Commit successful transactions and roll back
    failed transactions automatically.
    """

    with app_engine().begin() as conn:

        yield conn


# --------------------------------------------------
# 3. Application database schema
# --------------------------------------------------

DDL = [

    # Document metadata

    """
    CREATE TABLE IF NOT EXISTS api_documents (

        document_id uuid PRIMARY KEY,

        filename text NOT NULL,

        file_type text NOT NULL,

        file_size bigint NOT NULL,

        file_hash text NOT NULL,

        version integer NOT NULL,

        status text NOT NULL,

        total_chunks integer NOT NULL DEFAULT 0,

        error text,

        created_at timestamptz NOT NULL DEFAULT now(),

        updated_at timestamptz NOT NULL DEFAULT now()
    )
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_api_documents_hash
    ON api_documents(file_hash)
    """,

    # Conversation sessions

    """
    CREATE TABLE IF NOT EXISTS api_sessions (

        session_id uuid PRIMARY KEY,

        owner_id text,

        created_at timestamptz NOT NULL DEFAULT now()
    )
    """,

    """
    ALTER TABLE api_sessions
    ADD COLUMN IF NOT EXISTS owner_id text
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_api_sessions_owner
    ON api_sessions(owner_id)
    """,

    # Conversation messages

    """
    CREATE TABLE IF NOT EXISTS api_messages (

        response_id uuid PRIMARY KEY,

        session_id uuid NOT NULL
            REFERENCES api_sessions(session_id),

        question text NOT NULL,

        answer text NOT NULL,

        result jsonb NOT NULL,

        created_at timestamptz NOT NULL DEFAULT now()
    )
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_api_messages_session
    ON api_messages(session_id, created_at)
    """,

    # Evaluation results

    """
    CREATE TABLE IF NOT EXISTS api_evaluations (

        evaluation_id uuid PRIMARY KEY,

        response_id uuid NOT NULL
            REFERENCES api_messages(response_id),

        scores jsonb NOT NULL,

        evaluated_at timestamptz NOT NULL DEFAULT now()
    )
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_api_evaluations_response
    ON api_evaluations(response_id)
    """,

    # Persistent human review cases

    """
    CREATE TABLE IF NOT EXISTS api_escalations (

        escalation_id text PRIMARY KEY,

        request_id text NOT NULL UNIQUE,

        status text NOT NULL,

        packet jsonb NOT NULL,

        created_at timestamptz DEFAULT now()
    )
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_api_escalations_status
    ON api_escalations(status, created_at DESC)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_api_messages_request
    ON api_messages(
        session_id,
        (result->>'request_id')
    )
    """,
]


# --------------------------------------------------
# 4. Initialize application tables
# --------------------------------------------------

def init_tables() -> None:

    """Initialize application tables and indexes."""

    with tx() as conn:

        for ddl in DDL:

            conn.execute(text(ddl))
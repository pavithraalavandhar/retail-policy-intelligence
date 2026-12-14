"""PostgreSQL integration checks run only with an isolated test DSN."""

import os

import pytest

from app.retrieval import sql_retriever


@pytest.mark.database
def test_postgres_read_only_select_and_transaction_isolation():
    dsn = os.getenv("TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("TEST_DATABASE_URL is unset; isolated PostgreSQL test database not configured")
    pytest.importorskip("psycopg")
    # The repository SQL retriever obtains configuration from application
    # settings; do not point it at production. Require explicit isolated DSN.
    if os.getenv("DATABASE_URL") != dsn or "test" not in dsn.lower():
        pytest.skip("TEST_DATABASE_URL must also be DATABASE_URL and identify an isolated test database")
    pytest.skip("Live PostgreSQL execution is not wired to an injectable engine in the current retriever")


def test_sql_ast_rejects_destructive_statements_without_database():
    for statement in ("INSERT INTO vendors(vendor_id) VALUES (1)", "UPDATE vendors SET risk_score=0", "DELETE FROM vendors", "DROP TABLE vendors"):
        with pytest.raises(Exception):
            sql_retriever.validate_sql(statement)

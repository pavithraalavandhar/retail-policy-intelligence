"""Cached read-only engines (the old code rebuilt and disposed an engine per request)."""
from functools import lru_cache

from sqlalchemy import create_engine
from sqlalchemy.engine import URL, Engine

from app.config import get_settings


def _engine(database: str) -> Engine:
    s = get_settings()
    url = URL.create("postgresql+psycopg2", username=s.db_user, password=s.db_password,
                     host=s.db_host, port=s.db_port, database=database)
    return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=5,
                         connect_args={"options": "-c default_transaction_read_only=on"})


@lru_cache(maxsize=1)
def get_database_engine() -> Engine:
    """Read-only engine on the document DB (BM25 corpus, duplicate lookup)."""
    return _engine(get_settings().db_name)


@lru_cache(maxsize=1)
def get_sql_engine() -> Engine:
    """Read-only engine for NL2SQL. Set SQL_DB_NAME=retail_starter to evaluate on starter data."""
    return _engine(get_settings().sql_db_name)

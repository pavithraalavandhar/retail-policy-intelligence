"""Separate vector stores for retrieval and ingestion.

Read-only store:
    Used by semantic retrieval.

Write-capable store:
    Used by document ingestion and deletion.

Both stores access the same persisted pgvector table.
"""

import logging
import os

from functools import lru_cache

from app.config import get_settings


logger = logging.getLogger(__name__)


# --------------------------------------------------
# 1. Read-only vector store
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_read_vector_store():

    """Vector store for semantic evidence retrieval.

    Uses restricted database credentials.
    Never creates or modifies database objects.
    """

    from llama_index.vector_stores.postgres import (
        PGVectorStore,
    )

    s = get_settings()

    logger.info(
        "VECTOR_STORE | initializing read-only store"
    )

    return PGVectorStore.from_params(

        database=s.db_name,

        host=s.db_host,

        port=s.db_port,

        user=s.db_user,

        password=s.db_password,

        table_name=s.db_table_name,

        embed_dim=s.embed_dim,

        perform_setup=False,
    )


# --------------------------------------------------
# 2. Write-capable vector store
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_vector_store():

    """Vector store for document ingestion and deletion.

    Preserves the existing ingestion interface.
    """

    from llama_index.vector_stores.postgres import (
        PGVectorStore,
    )

    s = get_settings()

    logger.info(
        "VECTOR_STORE | initializing ingestion store"
    )

    return PGVectorStore.from_params(

        database=s.db_name,

        host=s.db_host,

        port=s.db_port,

        user=s.ingest_user,

        password=s.ingest_password,

        table_name=s.db_table_name,

        embed_dim=s.embed_dim,

        perform_setup=os.getenv("DB_VECTOR_SETUP", "false").lower() == "true",
    )
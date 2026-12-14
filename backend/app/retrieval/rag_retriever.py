"""RAG evidence retrieval: persisted pgvector semantic + BM25 + RRF.

Uses the existing app.database.vector_store.get_read_vector_store and
app.llm.get_embedding_model; it does NOT re-index documents or synthesize answers.
"""
import logging
import json
import re
from threading import RLock
from typing import Any

from sqlalchemy import text
from llama_index.core import VectorStoreIndex
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import TextNode
from llama_index.retrievers.bm25 import BM25Retriever

from app.config import get_settings
from app.database.sql_connection import get_database_engine
from app.database.vector_store import get_read_vector_store
from app.llm import get_embedding_model, get_azure_llm
from llama_index.core.vector_stores import MetadataFilters, MetadataFilter
from llama_index.core.vector_stores.utils import metadata_dict_to_node

logger = logging.getLogger(__name__)

_LOCK = RLock()
_FUSION_CACHE: dict[int, QueryFusionRetriever] = {}
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def load_bm25_nodes() -> list[TextNode]:
    """Load existing node IDs, text, and public metadata from the pgvector table."""
    table = get_settings().vector_physical_table
    if not _IDENTIFIER.fullmatch(table):
        raise ValueError("Invalid vector table identifier")

    # Existing ingestion uses the LlamaIndex PGVectorStore physical schema:
    # node_id, text, metadata_. The same node_id is used by semantic search.
    statement = text(
        f'SELECT node_id, text, metadata_ FROM "{table}" '
        "WHERE metadata_->>'active' = 'true'"
    )
    with get_database_engine().connect() as connection:
        rows = connection.execute(statement).mappings().all()

    nodes: list[TextNode] = []
    for row in rows:
        content = row["text"]
        if not content or not content.strip():
            continue
        metadata = row["metadata_"] or {}
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        if not isinstance(metadata, dict):
            raise ValueError("Unexpected pgvector metadata format")
        node_id = row["node_id"]
        if not node_id:
            raise ValueError("Stored chunk has no node_id; RRF cannot deduplicate")
        node = metadata_dict_to_node(metadata)
        node.set_content(content)
        if node.node_id != str(node_id):
            raise ValueError("Stored node ID mismatch")
        nodes.append(node)
    return nodes


def build_fusion_retriever(candidate_k: int = 10, result_k: int = 5) -> QueryFusionRetriever:
    """Build fusion over the same persisted chunks. No document re-embedding."""
    if candidate_k < result_k or result_k < 1:
        raise ValueError("Require candidate_k >= result_k >= 1")
    nodes = load_bm25_nodes()
    if not nodes:
        raise RuntimeError("No active indexed chunks found for BM25")

    vector_index = VectorStoreIndex.from_vector_store(
        vector_store=get_read_vector_store(), embed_model=get_embedding_model()
    )
    semantic = vector_index.as_retriever(similarity_top_k=candidate_k,
        filters=MetadataFilters(filters=[MetadataFilter(key="active", value="true")]))
    bm25 = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=min(candidate_k, len(nodes)))
    return QueryFusionRetriever(
        retrievers=[semantic, bm25],
        llm=get_azure_llm(),
        similarity_top_k=result_k,
        num_queries=1,  # no LLM-generated query expansion
        mode="reciprocal_rerank",
        use_async=False,
    )



def get_fusion_retriever(top_k: int = 5) -> QueryFusionRetriever:
    """Reuse cached fusion retrievers until indexed documents change."""

    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20")

    with _LOCK:

        cached = _FUSION_CACHE.get(top_k)

        if cached is not None:
            logger.info(
                "RAG_CACHE | HIT | top_k=%s",
                top_k
            )
            return cached

        logger.info(
            "RAG_CACHE | MISS | top_k=%s",
            top_k
        )

        retriever = build_fusion_retriever(
            candidate_k=max(top_k * 2, 10),
            result_k=top_k
        )

        _FUSION_CACHE[top_k] = retriever

        logger.info(
            "RAG_CACHE | BUILT | top_k=%s | cache_size=%s",
            top_k,
            len(_FUSION_CACHE)
        )

        return retriever


def refresh_rag_retriever() -> None:
    """Call after successful ingestion/deletion; in each worker if multi-process."""
    with _LOCK:
        _FUSION_CACHE.clear()



def fusion_search(question: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Return evidence only. RRF scores are rank-fusion scores, not confidence."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("A non-empty question is required")

    logger.info("RAG | BM25 + semantic + RRF started")

    hits = get_fusion_retriever(top_k).retrieve(question.strip())

    logger.info("RAG | total retrieved chunks=%s", len(hits))

    results = []

    for i, hit in enumerate(hits, start=1):

        node = hit.node

        metadata = {
            k: v
            for k, v in (node.metadata or {}).items()
            if not k.startswith("_")
        }

        content = node.get_content(metadata_mode="none")

        logger.info(
            "RAG | chunk=%s | filename=%s | page=%s | "
            "content_type=%s | rrf_score=%s | characters=%s",
            i,
            metadata.get("filename"),
            metadata.get("page_number"),
            metadata.get("content_type"),
            hit.score,
            len(content)
        )

        logger.debug(
            "RAG | chunk=%s | content:\n%s",
            i,
            content
        )

        results.append({
            "id": node.node_id,
            "text": content,
            "score": hit.score,
            "retrieval_method": "rrf",
            "metadata": metadata,
            "filename": metadata.get("filename"),
            "page_number": metadata.get("page_number"),
            "content_type": metadata.get("content_type"),
            "policy_document_id": metadata.get("policy_document_id"),
        })

    logger.info("RAG | completed chunks=%s", len(results))

    return results

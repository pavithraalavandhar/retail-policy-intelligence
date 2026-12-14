"""Execute independent document and SQL retrieval concurrently."""
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from app.retrieval.rag_retriever import fusion_search
from app.retrieval.sql_retriever import sql_search
logger = logging.getLogger(__name__)

def hybrid_search(document_question: str | None, sql_question: str | None, top_k: int = 5) -> dict:
    result = {"documents": [], "sql": None, "retrieval_error": None, "sql_error": None}
    tasks = [("RAG", document_question, lambda q: fusion_search(q, top_k), "documents", "retrieval_error"),
             ("SQL", sql_question, sql_search, "sql", "sql_error")]
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="hybrid") as pool:
        pending = {}
        for source, question, fn, key, error in tasks:
            if not question or not question.strip():
                result[error] = "MissingEvidenceQuestion"
                continue
            pending[pool.submit(copy_context().run, fn, question)] = (source, key, error)
        for future in as_completed(pending):
            source, key, error = pending[future]
            try:
                result[key] = future.result()
                logger.info("HYBRID | %s completed", source)
            except Exception as exc:
                result[error] = type(exc).__name__
                logger.error("HYBRID | %s failed: %s", source, type(exc).__name__)
    return result

"""Policy document endpoints: upload + index, list, detail."""
import hashlib
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import text

from app.api.deps import check_pagination, valid_uuid
from app.security.auth import require_admin
from app.config import get_settings
from app.database.app_store import tx
from app.database.sql_connection import get_database_engine
from app.ingestion.ingestion_service import ingest_document
from app.models.schema import DocumentDetail, DocumentList, DocumentUploadResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["Documents"], dependencies=[Depends(require_admin)])

MAX_FILE_SIZE = 10 * 1024 * 1024


@router.post("/upload", status_code=201, response_model=DocumentUploadResponse,
             response_model_exclude_none=True, summary="Upload Document")
async def upload_document(response: Response, file: UploadFile = File(...)):
    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(400, "Only PDF files are supported")
    try:
        data = await file.read(MAX_FILE_SIZE + 1)
    finally:
        await file.close()
    if not data:
        raise HTTPException(400, "File cannot be empty")
    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(413, "File exceeds 10 MB")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(400, "Invalid PDF signature")

    file_hash = hashlib.sha256(data).hexdigest()
    with tx() as conn:
        existing = conn.execute(text(
            "SELECT document_id, filename, file_type, file_size, version, total_chunks "
            "FROM api_documents WHERE file_hash=:h AND status='indexed' "
            "ORDER BY created_at DESC LIMIT 1"), {"h": file_hash}).mappings().first()
        if existing:
            response.status_code = 200
            return {**existing, "document_id": str(existing["document_id"]), "status": "duplicate"}
        version = conn.execute(text(
            "SELECT COALESCE(MAX(version),0)+1 FROM api_documents WHERE filename=:f"),
            {"f": file.filename}).scalar_one()
        document_id = str(uuid4())
        conn.execute(text(
            "INSERT INTO api_documents(document_id,filename,file_type,file_size,file_hash,version,status) "
            "VALUES (:id,:f,'.pdf',:size,:h,:v,'processing')"),
            {"id": document_id, "f": file.filename, "size": len(data), "h": file_hash, "v": version})

    # The vector database is the durable store. PDF bytes exist only during ingestion.
    with NamedTemporaryFile(suffix=".pdf", prefix=f"{document_id}-", delete=False) as temp:
        temp.write(data)
        path = Path(temp.name)
    try:
        result = await run_in_threadpool(ingest_document, str(path), document_id, file.filename)
        if result["status"] == "duplicate":
            # Vector store already holds this file although api_documents has no 'indexed' row.
            _set_status(document_id, "duplicate")
            response.status_code = 200
            return {"document_id": result.get("document_id") or document_id,
                    "filename": result["filename"], "status": "duplicate"}

        # Verify the chunks really reached pgvector before marking the document indexed.
        table = get_settings().vector_physical_table
        if not table.replace("_", "").isalnum():
            raise RuntimeError("Invalid vector table identifier")
        with get_database_engine().connect() as conn:
            chunks = conn.execute(
                text(f'SELECT count(*) FROM "{table}" WHERE metadata_->>\'policy_document_id\'=:id'),
                {"id": document_id}).scalar_one()
        with get_database_engine().connect() as conn:
            type_rows = conn.execute(
                text(f"""SELECT metadata_->>'content_type' AS content_type, COUNT(*) AS total
                     FROM "{table}" WHERE metadata_->>'policy_document_id'=:id
                     GROUP BY metadata_->>'content_type'"""),
                {"id": document_id},
            ).mappings().all()
        logger.info("STEP 6 DB VERIFIED COUNTS document=%s counts=%s", document_id,
                    {row["content_type"]: row["total"] for row in type_rows})
        if chunks < 1:
            # Some LlamaIndex versions serialize node metadata differently.
            # Diagnose actual rows instead of claiming chunking is the cause.
            with get_database_engine().connect() as diagnostic_conn:
                total = diagnostic_conn.execute(text(f'SELECT count(*) FROM "{table}"')).scalar_one()
                sample = diagnostic_conn.execute(text(f'SELECT metadata_ FROM "{table}" LIMIT 1')).scalar_one_or_none()
            logger.error('Vector verification mismatch: table=%s rows=%s expected_document=%s sample_metadata=%s',
                         table, total, document_id, str(sample)[:500])
            raise RuntimeError('Vector insertion/metadata verification failed; inspect table, database, and node metadata')
        with tx() as conn:
            conn.execute(text(
                "UPDATE api_documents SET status='indexed', total_chunks=:n, updated_at=now() "
                "WHERE document_id=:id"), {"n": chunks, "id": document_id})
        return {"document_id": document_id, "filename": file.filename, "file_type": ".pdf",
                "file_size": len(data), "status": "indexed", "total_chunks": chunks,
                "text_chunks": result["text_chunks"], "tables": result["tables"],
                "images": result["images"], "version": version}
    except Exception as exc:
        logger.exception("Document ingestion failed: %s", document_id)
        _set_status(document_id, "failed", str(exc)[:1500])
        raise HTTPException(500, "Ingestion failed; inspect document status and server logs") from exc
    finally:
        path.unlink(missing_ok=True)


def _set_status(document_id: str, status: str, error: str | None = None) -> None:
    with tx() as conn:
        conn.execute(text("UPDATE api_documents SET status=:s, error=:e, updated_at=now() "
                          "WHERE document_id=:id"), {"s": status, "e": error, "id": document_id})


@router.get("", response_model=DocumentList, summary="List Documents")
def list_documents(limit: int = 50, offset: int = 0):
    check_pagination(limit, offset)
    with tx() as conn:
        rows = conn.execute(text(
            "SELECT document_id, filename, file_type, file_size, version, status, total_chunks, "
            "created_at, updated_at FROM api_documents ORDER BY created_at DESC "
            "LIMIT :limit OFFSET :offset"), {"limit": limit, "offset": offset}).mappings().all()
        total = conn.execute(text("SELECT count(*) FROM api_documents")).scalar_one()
    return {"total": total, "documents": rows}


@router.get("/{document_id}", response_model=DocumentDetail, summary="Document Detail")
def document_detail(document_id: str):
    with tx() as conn:
        row = conn.execute(text("SELECT * FROM api_documents WHERE document_id=:id"),
                           {"id": valid_uuid(document_id)}).mappings().first()
    if not row:
        raise HTTPException(404, "Document not found")
    return row

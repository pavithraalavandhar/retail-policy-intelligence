from types import SimpleNamespace

import pytest
from llama_index.core.schema import TextNode
from sqlalchemy.exc import ProgrammingError

from app.ingestion import ingestion_service


def test_ingestion_existing_lookup_and_vector_cleanup(monkeypatch):
    class Result:
        rowcount = 3
        def mappings(self): return self
        def first(self): return {"document_id": "d1", "filename": "p.pdf"}
    class Conn:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def execute(self, *_a, **_k): return Result()
    class Engine:
        def __init__(self): self.disposed = False
        def connect(self): return Conn()
        def begin(self): return Conn()
        def dispose(self): self.disposed = True
    engine = Engine()
    settings = SimpleNamespace(vector_physical_table="chunks", ingest_user="u", ingest_password="pw", db_host="h", db_port=5432, db_name="db")
    monkeypatch.setattr(ingestion_service, "get_settings", lambda: settings)
    monkeypatch.setattr(ingestion_service, "create_engine", lambda *_a, **_kw: engine)
    monkeypatch.setattr("app.database.sql_connection.get_database_engine", lambda: engine)
    assert ingestion_service.find_existing_document("hash")["document_id"] == "d1"
    assert ingestion_service.cleanup_document_vectors("d1") == 3 and engine.disposed


def test_ingestion_missing_table_treated_as_empty(monkeypatch):
    class Orig(Exception): pgcode = "42P01"
    def fail(*_a, **_k): raise ProgrammingError("sql", {}, Orig())
    monkeypatch.setattr(ingestion_service, "get_validated_table_name", lambda: "chunks")
    class Conn:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        execute = fail
    monkeypatch.setattr("app.database.sql_connection.get_database_engine", lambda: SimpleNamespace(connect=lambda: Conn()))
    assert ingestion_service.find_existing_document("hash") is None


def _mock_ingestion(monkeypatch, tmp_path):
    path = tmp_path / "source.pdf"; path.write_bytes(b"%PDF synthetic")
    node = TextNode(text="Policy text", metadata={"page_number": 1})
    monkeypatch.setattr(ingestion_service, "get_vector_store", lambda: object())
    monkeypatch.setattr(ingestion_service, "find_existing_document", lambda _hash: None)
    monkeypatch.setattr(ingestion_service, "parse_document", lambda _path: [SimpleNamespace(text="# Policy\nText", metadata={"page_number": 1})])
    monkeypatch.setattr(ingestion_service, "extract_tables_and_clean_text", lambda docs: ([], docs))
    monkeypatch.setattr(ingestion_service, "chunk_documents", lambda _docs: [node])
    monkeypatch.setattr(ingestion_service, "build_table_nodes", lambda *_: [])
    monkeypatch.setattr(ingestion_service, "extract_images", lambda *_: [])
    monkeypatch.setattr(ingestion_service, "heading_catalog", lambda _docs: [])
    class Index:
        def __init__(self, **kwargs): pass
        @staticmethod
        def from_vector_store(**kwargs): return "index"
    monkeypatch.setattr(ingestion_service, "VectorStoreIndex", Index)
    monkeypatch.setattr(ingestion_service.StorageContext, "from_defaults", lambda **_kw: "storage")
    monkeypatch.setattr(ingestion_service, "get_embedding_model", lambda: "embedding")
    return path


def test_ingest_document_indexes_and_returns_counts(monkeypatch, tmp_path):
    path = _mock_ingestion(monkeypatch, tmp_path)
    result = ingestion_service.ingest_document(str(path), "doc-1", "policy.pdf")
    assert result["status"] == "indexed" and result["total_chunks"] == 1
    assert result["text_chunks"] == 1


def test_ingest_document_duplicate_empty_and_cleanup_on_index_failure(monkeypatch, tmp_path):
    path = tmp_path / "duplicate.pdf"; path.write_bytes(b"%PDF synthetic")
    monkeypatch.setattr(ingestion_service, "get_vector_store", lambda: object())
    monkeypatch.setattr(ingestion_service, "find_existing_document", lambda _hash: {"document_id": "existing", "filename": "same.pdf"})
    assert ingestion_service.ingest_document(str(path), "d", "p.pdf")["status"] == "duplicate"
    with pytest.raises(ValueError): ingestion_service.ingest_document(str(tmp_path / "no.pdf"), "d", "x.pdf")

    path = _mock_ingestion(monkeypatch, tmp_path)
    monkeypatch.setattr(ingestion_service, "VectorStoreIndex", lambda **_kw: (_ for _ in ()).throw(RuntimeError("embedding failure")))
    cleaned = []
    monkeypatch.setattr(ingestion_service, "cleanup_document_vectors", lambda did: cleaned.append(did))
    with pytest.raises(RuntimeError): ingestion_service.ingest_document(str(path), "doc-2", "p.pdf")
    assert cleaned == ["doc-2"]


def test_ingest_rejects_no_searchable_content(monkeypatch, tmp_path):
    path = tmp_path / "empty.pdf"; path.write_bytes(b"%PDF empty")
    monkeypatch.setattr(ingestion_service, "get_vector_store", lambda: object())
    monkeypatch.setattr(ingestion_service, "find_existing_document", lambda _h: None)
    monkeypatch.setattr(ingestion_service, "parse_document", lambda _p: [])
    monkeypatch.setattr(ingestion_service, "extract_tables_and_clean_text", lambda docs: ([], docs))
    monkeypatch.setattr(ingestion_service, "chunk_documents", lambda _d: [])
    monkeypatch.setattr(ingestion_service, "build_table_nodes", lambda *_: [])
    monkeypatch.setattr(ingestion_service, "extract_images", lambda *_: [])
    monkeypatch.setattr(ingestion_service, "heading_catalog", lambda _d: [])
    with pytest.raises(ValueError, match="No searchable"):
        ingestion_service.ingest_document(str(path), "d", "empty.pdf")

import os
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi.security import HTTPAuthorizationCredentials

from app import config, llm, observability
from app.database import app_store, sql_connection, vector_store
from app.notifications import email
from app.security import auth


def test_config_endpoint_and_threshold_validation(monkeypatch):
    assert config.normalise_azure_endpoint("https://resource.openai.azure.com/path") == "https://resource.openai.azure.com/"
    assert config.normalise_azure_endpoint("local") == "local"
    with pytest.raises(ValueError): config._req("NOT_CONFIGURED")
    monkeypatch.setenv("RELEVANCE_THRESHOLD", "1.2")
    with pytest.raises(ValueError): config.relevance_threshold()
    monkeypatch.setenv("RELEVANCE_THRESHOLD", ".7")
    assert config.relevance_threshold() == .7
    for name, value in {"DB_USER":"u", "DB_PASSWORD":"p", "DB_NAME":"n", "AZURE_OPENAI_ENDPOINT":"https://a/", "AZURE_OPENAI_API_KEY":"key-placeholder", "AZURE_OPENAI_API_VERSION":"v", "AZURE_OPENAI_DEPLOYMENT":"emb", "AZURE_OPENAI_LLM_DEPLOYMENT":"chat"}.items(): monkeypatch.setenv(name, value)
    config.get_settings.cache_clear()
    settings = config.get_settings()
    assert settings.db_user == "u" and settings.vector_physical_table == "data_retail_policy_documents"
    config.get_settings.cache_clear()


def test_auth_issuer_claims_and_role_guards(monkeypatch):
    monkeypatch.setenv("JWT_ISSUER", "example.auth0.com")
    monkeypatch.setenv("JWT_AUDIENCE", "api")
    monkeypatch.setenv("JWT_ROLES_CLAIM", "roles")
    monkeypatch.setattr(auth, "_jwks", lambda: SimpleNamespace(get_signing_key_from_jwt=lambda _token: SimpleNamespace(key="public")))
    import jwt
    monkeypatch.setattr(jwt, "decode", lambda *_a, **_k: {"sub": "user-1", "roles": ["compliance", " "]})
    user = auth.current_user(HTTPAuthorizationCredentials(scheme="Bearer", credentials="token"))
    assert user == {"sub": "user-1", "roles": ["compliance"]}
    assert auth._issuer() == "https://example.auth0.com"
    with pytest.raises(Exception): auth.require_reviewer({"roles": ["guest"]})
    assert auth.require_reviewer({"roles": ["legal"]})["roles"] == ["legal"]
    with pytest.raises(Exception): auth.require_admin({"roles": ["legal"]})
    assert auth.require_admin({"roles": ["admin"]})
    with pytest.raises(Exception): auth.current_user(None)


def test_database_engine_construction_is_mocked(monkeypatch):
    settings = SimpleNamespace(db_user="user", db_password="pass-placeholder", db_host="localhost", db_port=5432, db_name="testdb", sql_db_name="starter")
    monkeypatch.setattr(sql_connection, "get_settings", lambda: settings)
    engines = []
    monkeypatch.setattr(sql_connection, "create_engine", lambda url, **kw: (engines.append((url, kw)) or "engine"))
    assert sql_connection.get_database_engine() == "engine"
    assert sql_connection.get_sql_engine() == "engine"
    assert engines[0][1]["connect_args"]["options"].endswith("read_only=on")
    monkeypatch.setattr(app_store, "get_settings", lambda: settings)
    monkeypatch.setattr(app_store, "create_engine", lambda url, **kw: (engines.append((url, kw)) or "app-engine"))
    monkeypatch.setenv("DB_USER", "user"); monkeypatch.setenv("DB_PASSWORD", "pass-placeholder")
    app_store.app_engine.cache_clear()
    assert app_store.app_engine() == "app-engine"
    app_store.app_engine.cache_clear()
    monkeypatch.setattr(vector_store, "get_settings", lambda: SimpleNamespace(db_name="db", db_host="h", db_port=5432, db_user="read", db_password="p", ingest_user="write", ingest_password="pw", db_table_name="v", embed_dim=1536))
    class PG:
        @staticmethod
        def from_params(**kw): return kw
    import sys
    monkeypatch.setitem(sys.modules, "llama_index.vector_stores.postgres", SimpleNamespace(PGVectorStore=PG))
    assert vector_store.get_read_vector_store()["perform_setup"] is False
    monkeypatch.setenv("DB_VECTOR_SETUP", "true")
    vector_store.get_vector_store.cache_clear()
    assert vector_store.get_vector_store()["perform_setup"] is True
    vector_store.get_read_vector_store.cache_clear(); vector_store.get_vector_store.cache_clear()


def test_app_store_transactions_commit_and_init(monkeypatch):
    events = []
    class Connection:
        def __enter__(self): events.append("begin"); return self
        def __exit__(self, typ, *_): events.append("rollback" if typ else "commit")
        def execute(self, statement): events.append("ddl")
    class Engine:
        def begin(self): return Connection()
    monkeypatch.setattr(app_store, "app_engine", lambda: Engine())
    with app_store.tx() as conn: conn.execute("work")
    app_store.init_tables()
    assert events.count("commit") == 2 and events.count("ddl") == len(app_store.DDL) + 1


def test_llm_wrappers_capture_success_and_propagate_failure(monkeypatch):
    monkeypatch.setattr(llm, "observation", lambda *_a, **_k: _context())
    monkeypatch.setattr(llm, "update", lambda *_a, **_k: None)
    monkeypatch.setattr(llm, "_capture_generation", lambda *_a, **_k: None)
    monkeypatch.setattr(llm, "get_settings", lambda: SimpleNamespace(llm_model="model"))
    class Model:
        def structured_predict(self, *_a, **_kw): return {"answer": "ok"}
        def complete(self, prompt): return "done"
    monkeypatch.setattr(llm, "get_azure_llm", lambda: Model())
    assert llm.structured_predict(SimpleNamespace(__name__="Result"), "prompt", query="q")["answer"] == "ok"
    assert llm.complete("prompt") == "done"
    class Schema: __name__ = "Schema"
    assert llm.risk_structured_predict(Schema, "prompt") == llm.structured_predict(Schema, "prompt")
    monkeypatch.setattr(llm, "get_azure_llm", lambda: SimpleNamespace(complete=lambda *_: (_ for _ in ()).throw(RuntimeError())))
    with pytest.raises(RuntimeError): llm.complete("prompt")


@contextmanager
def _context(): yield None


def test_email_notification_validates_config_and_sends_without_sensitive_evidence(monkeypatch):
    packet = {"escalation_id": "e1", "priority": "P2", "recommended_reviewer": "legal", "evidence": {"private": "never email"}}
    for name in ("SMTP_HOST", "SMTP_USERNAME", "SMTP_PASSWORD", "APPLICATION_EMAIL", "SUPPORT_EMAIL"): monkeypatch.delenv(name, raising=False)
    assert email.notify_escalation(packet) is False
    for name, value in {"SMTP_HOST":"smtp", "SMTP_USERNAME":"user", "SMTP_PASSWORD":"pw-placeholder", "APPLICATION_EMAIL":"a@example.test", "SUPPORT_EMAIL":"b@example.test", "REVIEW_DASHBOARD_URL":"https://review.test"}.items(): monkeypatch.setenv(name, value)
    captured = {}
    class SMTP:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def ehlo(self): pass
        def starttls(self, **kw): pass
        def login(self, *_): pass
        def send_message(self, msg): captured["message"] = msg; return {}
    monkeypatch.setattr(email.smtplib, "SMTP", SMTP)
    assert email.notify_escalation(packet) is True
    assert "never email" not in captured["message"].get_content()
    assert email.notify_escalation({"escalation_id": "missing"}) is False

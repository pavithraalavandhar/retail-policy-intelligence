from contextlib import contextmanager
from datetime import datetime, timezone
from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException, Response, UploadFile

from app.api import documents, evaluation, reviews, sessions
from app.agent.escalation_agent import ReviewDecision


class DBResult:
    def __init__(self, *, one=None, rows=None, first=None): self.one, self.rows, self.first_value = one, rows or [], first
    def scalar_one(self): return self.one
    def scalar(self): return self.one
    def mappings(self): return self
    def all(self): return self.rows
    def first(self): return self.first_value


class DB:
    def __init__(self, results): self.results, self.calls = list(results), []
    def execute(self, statement, params=None):
        self.calls.append((str(statement), params))
        return self.results.pop(0) if self.results else DBResult()


def set_tx(monkeypatch, module, conn):
    @contextmanager
    def tx(): yield conn
    monkeypatch.setattr(module, "tx", tx)


def test_session_endpoints_create_list_and_reload(monkeypatch):
    now = datetime.now(timezone.utc)
    conn = DB([DBResult(one=now)]); set_tx(monkeypatch, sessions, conn)
    created = sessions.create_session({"sub": "owner"})
    assert created["created_at"] == now and "owner" in str(conn.calls[0][1])
    conn = DB([DBResult(rows=[{"session_id": "s", "created_at": now, "message_count": 1, "last_activity": now, "title": "question"}]), DBResult(one=1)])
    set_tx(monkeypatch, sessions, conn)
    assert sessions.list_sessions(user={"sub": "owner"})["total"] == 1
    sid = str(uuid4())
    conn = DB([DBResult(one=1), DBResult(rows=[{"response_id": "r", "question": "q", "answer": "a", "result": {"status": "completed", "citations": []}, "created_at": now}])])
    set_tx(monkeypatch, sessions, conn)
    messages = sessions.session_messages(sid, user={"sub": "owner"})
    assert messages["messages"][0]["status"] == "completed"


def test_session_endpoints_validate_pagination_uuid_and_owner(monkeypatch):
    with pytest.raises(HTTPException): sessions.list_sessions(limit=0, user={"sub": "u"})
    with pytest.raises(HTTPException): sessions.session_messages("bad", user={"sub": "u"})
    set_tx(monkeypatch, sessions, DB([DBResult(one=None)]))
    with pytest.raises(HTTPException) as error: sessions.session_messages(str(uuid4()), user={"sub": "u"})
    assert error.value.status_code == 404


def test_document_list_detail_and_upload_rejections(monkeypatch):
    now = datetime.now(timezone.utc)
    set_tx(monkeypatch, documents, DB([DBResult(rows=[{"filename": "p.pdf"}]), DBResult(one=1)]))
    assert documents.list_documents()["total"] == 1
    did = str(uuid4())
    set_tx(monkeypatch, documents, DB([DBResult(first={"document_id": did, "file_hash": "hash"})]))
    assert documents.document_detail(did)["file_hash"] == "hash"
    with pytest.raises(HTTPException): documents.document_detail("invalid")
    set_tx(monkeypatch, documents, DB([DBResult(first=None)]))
    with pytest.raises(HTTPException) as error: documents.document_detail(str(uuid4()))
    assert error.value.status_code == 404

    async def attempt(filename, data):
        upload = UploadFile(file=BytesIO(data), filename=filename)
        return await documents.upload_document(Response(), upload)
    with pytest.raises(HTTPException): import asyncio; asyncio.run(attempt("file.txt", b"x"))
    with pytest.raises(HTTPException): import asyncio; asyncio.run(attempt("empty.pdf", b""))
    with pytest.raises(HTTPException): import asyncio; asyncio.run(attempt("fake.pdf", b"not pdf"))


def test_document_upload_duplicate_hash(monkeypatch):
    existing = {"document_id": "d", "filename": "policy.pdf", "file_type": ".pdf", "file_size": 8, "version": 1, "total_chunks": 2}
    set_tx(monkeypatch, documents, DB([DBResult(first=existing)]))
    import asyncio
    response = Response()
    result = asyncio.run(documents.upload_document(response, UploadFile(file=BytesIO(b"%PDF-abc"), filename="policy.pdf")))
    assert result["status"] == "duplicate" and response.status_code == 200


def test_evaluation_api_stores_and_lists_quality_results(monkeypatch):
    rid = str(uuid4())
    conn = DB([DBResult(first={"question": "q", "answer": "a", "result": {"_evaluation_evidence": {"documents": [{"text": "e"}]}}}), DBResult()])
    set_tx(monkeypatch, evaluation, conn)
    async def thread(fn, *args, **kwargs): return fn(*args, **kwargs)
    monkeypatch.setattr(evaluation, "run_in_threadpool", thread)
    monkeypatch.setattr(evaluation, "evaluate_quality", lambda *args: {"passed": True})
    import asyncio
    result = asyncio.run(evaluation.evaluate_response(rid))
    assert result["evaluation"]["passed"] is True
    set_tx(monkeypatch, evaluation, DB([DBResult(rows=[{"scores": {"passed": True}}])]))
    assert evaluation.list_evaluations(rid)["evaluations"]
    set_tx(monkeypatch, evaluation, DB([DBResult(first=None)]))
    with pytest.raises(HTTPException) as error: asyncio.run(evaluation.evaluate_response(rid))
    assert error.value.status_code == 404


def test_review_access_decisions_and_notification(monkeypatch):
    assert reviews.can_review_case({"recommended_reviewer": "legal"}, {"roles": ["legal"]})
    assert not reviews.can_review_case({"recommended_reviewer": "legal"}, {"roles": ["admin"]})
    assert reviews.can_review_case({"recommended_reviewer": "security"}, {"roles": ["security"]})
    assert reviews.can_review_case({"recommended_reviewer": "mystery"}, {"roles": ["admin"]})
    packet = {"status": "pending_human_review", "request_id": "r", "recommended_reviewer": "compliance"}
    monkeypatch.setattr(reviews, "get_case", lambda _id: packet)
    assert reviews.authorized_case("e", {"roles": ["compliance"]}) == packet
    with pytest.raises(HTTPException) as forbidden: reviews.authorized_case("e", {"roles": ["security"]})
    assert forbidden.value.status_code == 403
    monkeypatch.setattr(reviews, "list_cases", lambda _status: [packet, {"recommended_reviewer": "legal"}])
    assert len(reviews.cases(user={"roles": ["compliance"]})["cases"]) == 1

    async def thread(fn, *args, **kwargs): return fn(*args, **kwargs)
    monkeypatch.setattr(reviews, "run_in_threadpool", thread)
    monkeypatch.setattr(reviews, "resume_review", lambda *_: {"status": "reviewed", "answer": "a"})
    monkeypatch.setattr(reviews, "save_review_result", lambda *_: None)
    import asyncio
    body = ReviewDecision(decision="approved")
    outcome = asyncio.run(reviews.decide("e", body, {"roles": ["compliance"], "sub": "reviewer"}))
    assert outcome["result"]["status"] == "reviewed"
    monkeypatch.setattr(reviews, "notify_escalation", lambda _p: True)
    assert asyncio.run(reviews.resend_notification("e", {"roles": ["compliance"]}))["notification_sent"] is True
    monkeypatch.setattr(reviews, "notify_escalation", lambda _p: False)
    with pytest.raises(HTTPException) as error: asyncio.run(reviews.resend_notification("e", {"roles": ["compliance"]}))
    assert error.value.status_code == 503

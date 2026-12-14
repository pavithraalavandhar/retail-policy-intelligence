"""Conversation sessions: create one, list them, and reload a full conversation.

Flow: POST /api/sessions -> session_id -> pass it to POST /api/query on every turn.
After logout/login the client calls GET /api/sessions, then GET /api/sessions/{id}/messages.
"""
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text

from app.api.deps import check_pagination, require_local, valid_uuid
from app.security.auth import current_user
from app.database.app_store import tx
from app.models.schema import SessionCreated, SessionList, SessionMessages

router = APIRouter(prefix="/sessions", tags=["Sessions"], dependencies=[Depends(require_local)])


@router.post("", status_code=201, response_model=SessionCreated, summary="Create Session")
def create_session(user: dict = Depends(current_user)):
    session_id = str(uuid4())
    with tx() as conn:
        created_at = conn.execute(text(
            "INSERT INTO api_sessions(session_id,owner_id) VALUES (:id,:owner) RETURNING created_at"),
            {"id": session_id, "owner": user["sub"]}).scalar_one()
    return {"session_id": session_id, "created_at": created_at}


@router.get("", response_model=SessionList, summary="List Sessions")
def list_sessions(limit: int = 50, offset: int = 0, user: dict = Depends(current_user)):
    check_pagination(limit, offset)
    with tx() as conn:
        rows = conn.execute(text("""
            SELECT s.session_id, s.created_at,
                   count(m.response_id)                AS message_count,
                   COALESCE(max(m.created_at), s.created_at) AS last_activity,
                   (SELECT left(question, 80) FROM api_messages
                     WHERE session_id = s.session_id ORDER BY created_at LIMIT 1) AS title
            FROM api_sessions s LEFT JOIN api_messages m ON m.session_id = s.session_id
            WHERE s.owner_id=:owner
            GROUP BY s.session_id, s.created_at
            ORDER BY last_activity DESC LIMIT :limit OFFSET :offset"""),
            {"limit": limit, "offset": offset, "owner": user["sub"]}).mappings().all()
        total = conn.execute(text("SELECT count(*) FROM api_sessions WHERE owner_id=:owner"), {"owner": user["sub"]}).scalar_one()
    return {"total": total, "sessions": rows}


@router.get("/{session_id}/messages", response_model=SessionMessages, summary="Session Messages")
def session_messages(session_id: str, limit: int = 50, offset: int = 0, user: dict = Depends(current_user)):
    check_pagination(limit, offset)
    sid = valid_uuid(session_id)
    with tx() as conn:
        if not conn.execute(text("SELECT 1 FROM api_sessions WHERE session_id=:id AND owner_id=:owner"), {"id": sid, "owner": user["sub"]}).scalar():
            raise HTTPException(404, "Session not found")
        rows = conn.execute(text(
            "SELECT response_id, question, answer, result, created_at FROM api_messages "
            "WHERE session_id=:id ORDER BY created_at, response_id LIMIT :lim OFFSET :off"),
            {"id": sid, "lim": limit, "off": offset}).mappings().all()
    messages = []
    for r in rows:
        res = r["result"] or {}
        messages.append({
            "response_id": r["response_id"], "question": r["question"], "answer": r["answer"],
            "status": res.get("status"), "route": res.get("route"),
            "risk_level": res.get("risk_level"), "confidence": res.get("confidence"),
            "citations": res.get("citations") or [], "escalation": res.get("escalation"),
            "created_at": r["created_at"]})
    return {"session_id": sid, "messages": messages}

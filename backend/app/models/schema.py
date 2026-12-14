"""Request / response models for the public API."""
from datetime import datetime
from typing import Any
from uuid import UUID
from pydantic import BaseModel, Field
# ---------- documents ----------
class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    status: str  # indexed | duplicate
    file_type: str | None = None
    file_size: int | None = None
    total_chunks: int | None = None
    text_chunks: int | None = None
    tables: int | None = None
    images: int | None = None
    version: int | None = None


class DocumentSummary(BaseModel):
    document_id: UUID
    filename: str
    file_type: str
    file_size: int
    version: int
    status: str
    total_chunks: int
    created_at: datetime
    updated_at: datetime


class DocumentList(BaseModel):
    total: int
    documents: list[DocumentSummary]


class DocumentDetail(DocumentSummary):
    file_hash: str
    error: str | None = None


# ---------- sessions ----------
class SessionCreated(BaseModel):
    session_id: str
    created_at: datetime


class SessionSummary(BaseModel):
    session_id: UUID
    title: str | None = Field(None, description="First question of the conversation")
    message_count: int
    created_at: datetime
    last_activity: datetime


class SessionList(BaseModel):
    total: int
    sessions: list[SessionSummary]


class SessionMessage(BaseModel):
    response_id: UUID
    question: str
    answer: str
    status: str | None = None
    route: str | None = None
    risk_level: str | None = None
    confidence: float | None = None
    citations: list[dict[str, Any]] = Field(default_factory=list)
    escalation: dict[str, Any] | None = None
    created_at: datetime


class SessionMessages(BaseModel):
    session_id: str
    messages: list[SessionMessage]


# ---------- query ----------
class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000, description="User question about retail policies")
    session_id: UUID | None = Field(
        default=None,
        description="Session from POST /api/sessions. Omit to start a new session automatically.")



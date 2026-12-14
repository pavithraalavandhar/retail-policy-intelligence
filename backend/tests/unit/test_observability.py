from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from app import observability


def test_progress_sink_and_details(monkeypatch):
    events = []
    token = observability.progress_sink.set(events.append)
    try:
        observability.emit_progress("stage", "completed", count=2)
        observability.emit_progress("stage", "x")
    finally: observability.progress_sink.reset(token)
    assert events[0]["count"] == 2
    assert observability.progress_details("Retrieval Agent", {}, {"documents": [1], "sql": {"results": [1, 2]}}) == {"retry_count": 0, "document_count": 1, "sql_row_count": 2}
    details = observability.progress_details("Intent Classification Agent", {}, {"current_plan": {"route": "hybrid"}, "preliminary_risk": "medium"})
    assert details["route"] == "hybrid" and details["risk_level"] == "medium"


def test_client_disabled_and_safe_updates(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False); monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    observability.client.cache_clear()
    assert observability.client() is None
    class Bad:
        def update(self, **_): raise RuntimeError()
    observability.update(Bad(), x=1)
    observability.update(None, x=1)


def test_summary_allowlists_and_capture_fallback(monkeypatch):
    monkeypatch.setattr("app.security.guardrails.mask_pii", lambda s: f"masked:{s}")
    assert observability.summary({"question": "secret", "unlisted": "omit", "retry_count": 2}) == {"question": "masked:secret", "retry_count": 2}
    assert observability.summary(object()) is None
    seen = []
    monkeypatch.setattr(observability, "update", lambda _obs, **kw: seen.append(kw))
    observability.capture(object(), "input", {"question": "x"})
    assert seen


def test_observation_lifecycle_and_error_metadata(monkeypatch):
    calls = []
    class Obs:
        def __enter__(self): return self
        def __exit__(self, *_): calls.append("closed")
        def update(self, **kw): calls.append(kw)
    class Client:
        def create_trace_id(self, seed): return "trace"
        def start_as_current_observation(self, **kw): calls.append(kw); return Obs()
    monkeypatch.setattr(observability, "client", lambda: Client())
    with pytest.raises(RuntimeError):
        with observability.observation("root", root=True, rid="id"):
            raise RuntimeError("secret payload")
    assert any(x == "RuntimeError" for x in [call.get("status_message") for call in calls if isinstance(call, dict)])
    assert "closed" in calls


def test_traced_executes_agent_once_and_emits_progress(monkeypatch):
    monkeypatch.setattr(observability, "observation", lambda *_a, **_k: _null_context())
    captured = []
    monkeypatch.setattr(observability, "capture", lambda *a, **k: captured.append((a, k)))
    events = []
    token = observability.progress_sink.set(events.append)
    count = []
    try:
        fn = observability.traced("Retrieval Agent", lambda state: "compose")(lambda state: (count.append(1) or {"documents": [{"x": 1}], "quality_scores": {"passed": True, "confidence": .9}}))
        out = fn({"retry_count": 1})
    finally: observability.progress_sink.reset(token)
    assert len(count) == 1 and out["quality_scores"]["passed"]
    assert any(item["stage"] == "Quality Check" for item in events)


@contextmanager
def _null_context(): yield None


def test_query_trace_and_trace_result_without_langfuse(monkeypatch):
    with observability.query_trace("request-1") as obs:
        assert obs is None and observability.request_id.get() == "request-1"
    observability.trace_input("question")
    observability.trace_result(None, {"status": "completed"})
    observability.record_scores({"quality_scores": {"passed": True}})

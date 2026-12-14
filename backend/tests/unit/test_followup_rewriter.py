from types import SimpleNamespace

import pytest

from app.agent import followup_rewriter


def test_rewrite_followup_passes_recent_context(monkeypatch):
    class Fake:
        def invoke(self, messages):
            import json
            payload = json.loads(messages[1][1])
            assert payload["history"] == [{"q": 2}, {"q": 3}, {"q": 4}, {"q": 5}]
            return SimpleNamespace(status="allowed", standalone_query="What is vendor V1's status?")
    monkeypatch.setattr(followup_rewriter, "_classifier", lambda: Fake())
    assert followup_rewriter.rewrite_followup("What is its status?", [{"q": i} for i in range(6)]) == "What is vendor V1's status?"


@pytest.mark.parametrize("status", ["out_of_scope", "prompt_injection_suspected", "clarification_required"])
def test_rewriter_rejects_non_allowed_classification(monkeypatch, status):
    monkeypatch.setattr(followup_rewriter, "validate_and_rewrite", lambda *_: SimpleNamespace(status=status, standalone_query=""))
    with pytest.raises(ValueError, match="rejected"):
        followup_rewriter.rewrite_followup("bad", [])


def test_rewriter_validation_exceptions_propagate(monkeypatch):
    monkeypatch.setattr(followup_rewriter, "_classifier", lambda: SimpleNamespace(invoke=lambda *_: (_ for _ in ()).throw(RuntimeError())))
    with pytest.raises(RuntimeError): followup_rewriter.validate_and_rewrite("followup", [])

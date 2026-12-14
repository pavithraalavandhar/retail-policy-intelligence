from types import SimpleNamespace

import pytest

from app.evaluation import quality


@pytest.mark.parametrize("score", [0.8, 0.85, 0.95])
def test_quality_passes_scores_at_or_above_threshold(monkeypatch, score):
    monkeypatch.setattr(quality, "get_quality_thresholds", lambda: {"relevance": 0.8, "faithfulness": 0.8, "confidence": 0.8})
    monkeypatch.setattr(quality, "structured_predict", lambda *_args, **_kwargs: SimpleNamespace(relevance=score, faithfulness=score, confidence=score, explanation="Supported"))
    result = quality.evaluate_quality("q", "a", "evidence")
    assert result["passed"] is True


def test_quality_fails_below_threshold(monkeypatch):
    monkeypatch.setattr(quality, "get_quality_thresholds", lambda: {"relevance": 0.8, "faithfulness": 0.8, "confidence": 0.8})
    monkeypatch.setattr(quality, "structured_predict", lambda *_a, **_k: SimpleNamespace(relevance=0.79, faithfulness=0.9, confidence=0.9, explanation="Weak relevance"))
    result = quality.evaluate_quality("q", "a", "evidence")
    assert result["passed"] is False and result["failure_reasons"]


@pytest.mark.parametrize(("q", "a", "e", "reason"), [
    ("", "a", "e", "Empty user question"),
    ("q", "a", "", "No retrieved evidence"),
    ("q", "", "e", "Empty generated answer"),
])
def test_quality_rejects_empty_inputs(monkeypatch, q, a, e, reason):
    result = quality.evaluate_quality(q, a, e)
    assert result["passed"] is False and reason in result["failure_reasons"]


def test_quality_provider_failure_is_structured(monkeypatch):
    monkeypatch.setattr(quality, "get_quality_thresholds", lambda: {"relevance": 0.7, "faithfulness": 0.8, "confidence": 0.8})
    monkeypatch.setattr(quality, "structured_predict", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError()))
    assert quality.evaluate_quality("q", "a", "e") ["error"] == "Quality judge unavailable"


def test_quality_invalid_threshold_configuration_fails_closed(monkeypatch):
    monkeypatch.setattr(quality, "get_quality_thresholds", lambda: (_ for _ in ()).throw(ValueError()))
    assert quality.evaluate_quality("q", "a", "e")["passed"] is False


def test_evidence_text_combines_documents_and_sql():
    text = quality.evidence_text([{"text": "Policy"}], {"results": [], "row_count": 0})
    assert "[D1] Policy" in text and "[SQL]" in text

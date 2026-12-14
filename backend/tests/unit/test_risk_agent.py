from types import SimpleNamespace

from app.agent import risk_agent


def verdict(risk="low", review=False, reason=""):
    return SimpleNamespace(risk_level=risk, rationale="Assessment completed", requires_review=review, review_reason=reason)


def test_risk_agent_allows_validated_informational_answer(monkeypatch, pii_safe, base_state):
    monkeypatch.setattr(risk_agent, "structured_predict", lambda *_a, **_k: verdict())
    state = {**base_state, "compliance_status": "passed"}
    result = risk_agent.risk_node(state)
    assert result["needs_human_review"] is False
    assert result["risk_assessment"]["risk_level"] == "low"


def test_risk_agent_preserves_preliminary_high(monkeypatch, pii_safe, base_state):
    monkeypatch.setattr(risk_agent, "structured_predict", lambda *_a, **_k: verdict("low"))
    result = risk_agent.risk_node({**base_state, "preliminary_risk": "high", "compliance_status": "passed"})
    assert result["risk_assessment"]["risk_level"] == "high"


def test_risk_agent_enforces_mandatory_review(monkeypatch, pii_safe, base_state):
    monkeypatch.setattr(risk_agent, "structured_predict", lambda *_a, **_k: verdict())
    result = risk_agent.risk_node({**base_state, "assessment": {"mandatory_human_review": True, "review_reason": "Legal approval required"}, "compliance_status": "passed"})
    assert result["needs_human_review"] is True
    assert "Legal approval required" in result["review_reasons"]


def test_risk_agent_escalates_unresolved_quality_or_compliance(monkeypatch, pii_safe, base_state, failed_quality):
    monkeypatch.setattr(risk_agent, "structured_predict", lambda *_a, **_k: verdict())
    result = risk_agent.risk_node({**base_state, "quality_scores": failed_quality, "compliance_status": "failed"})
    assert result["needs_human_review"] is True
    assert any("Quality" in reason for reason in result["review_reasons"])


def test_risk_agent_fails_closed_if_model_errors(monkeypatch, pii_safe, base_state):
    monkeypatch.setattr(risk_agent, "structured_predict", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError()))
    result = risk_agent.risk_node({**base_state, "compliance_status": "passed"})
    assert result["needs_human_review"] is True
    assert result["node_errors"][0]["node"] == "risk"

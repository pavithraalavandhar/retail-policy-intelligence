import pytest

from app.graph import agent_graph as graph


@pytest.mark.parametrize(("state", "expected"), [
    ({"input_status": "allowed", "current_plan": {"route": "rag"}}, "retrieval"),
    ({"input_status": "rejected", "current_plan": {"route": "rag"}}, "compose"),
    ({"input_status": "allowed", "routing_error": "ValueError"}, "compose"),
    ({"input_status": "allowed", "current_plan": {"route": "invalid"}}, "compose"),
])
def test_after_intent(state, expected):
    assert graph.after_intent(state) == expected


def test_low_risk_passed_sufficient_evidence_routes_to_composer():
    state = {"retry_count": 0, "quality_scores": {"passed": True}, "evidence_sufficient": True, "preliminary_risk": "low", "assessment": {}}
    assert graph.after_retrieval(state) == "compose"


@pytest.mark.parametrize("state", [
    {"retry_count": 0, "quality_scores": {"passed": False}, "evidence_sufficient": True, "preliminary_risk": "low"},
    {"retry_count": 0, "quality_scores": {"passed": True}, "evidence_sufficient": True, "preliminary_risk": "medium"},
    {"retry_count": 0, "quality_scores": {"passed": True}, "evidence_sufficient": False, "preliminary_risk": "low"},
    {"retry_count": 0, "quality_scores": {"passed": True}, "evidence_sufficient": True, "preliminary_risk": "low", "retrieval_error": "Timeout"},
])
def test_failed_quality_medium_risk_or_error_routes_to_compliance(state):
    assert graph.after_retrieval(state) == "compliance"


def test_retry_always_routes_from_retrieval_to_compliance():
    assert graph.after_retrieval({"retry_count": 1, "quality_scores": {"passed": True}}) == "compliance"


@pytest.mark.parametrize(("state", "expected"), [
    ({"retry_count": 0, "assessment": {"mandatory_human_review": True}}, "escalation"),
    ({"retry_count": 0, "compliance_status": "passed", "quality_scores": {"passed": True}}, "risk"),
    ({"retry_count": 0, "compliance_status": "failed"}, "reflection"),
    ({"retry_count": 1, "compliance_status": "failed"}, "risk"),
])
def test_compliance_routes(state, expected):
    assert graph.after_compliance(state) == expected


def test_risk_handoff_and_non_handoff_routes():
    assert graph.after_risk({"needs_human_review": True}) == "escalation"
    assert graph.after_risk({"needs_human_review": False}) == "compose"
    assert graph.after_risk({}) == "escalation"


def test_reflection_acceptance_clears_stale_attempt_state(monkeypatch, base_state):
    update = {"retry_count": 1, "compliance_status": "pending", "current_plan": {"route": "hybrid"}, "route": "hybrid"}
    monkeypatch.setattr(graph, "reflection_node", lambda _state: update)
    state = {**base_state, "documents": [{"text": "old"}], "quality_scores": {"passed": False}}
    result = graph.reflect(state)
    assert result["retry_count"] == 1
    assert result["documents"] == []
    assert result["quality_scores"] == {}
    assert result["effective_retrieval_route"] == "hybrid"


def test_reflection_rejected_when_retry_already_used(monkeypatch, base_state):
    monkeypatch.setattr(graph, "reflection_node", lambda _state: {"retry_count": 2, "compliance_status": "pending", "current_plan": {"route": "rag"}})
    assert graph.reflect({**base_state, "retry_count": 1})["compliance_status"] == "failed"

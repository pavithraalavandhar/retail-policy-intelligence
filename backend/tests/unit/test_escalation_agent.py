import pytest

from app.agent import escalation_agent


def test_escalation_requires_explicit_handoff_decision(base_state):
    with pytest.raises(ValueError, match="explicit"):
        escalation_agent.escalation_manager_node(base_state)


def test_escalation_packet_creation_preserves_context(monkeypatch, pii_safe, base_state):
    monkeypatch.setattr(escalation_agent, "_brief", lambda *_: escalation_agent.ReviewerBrief(summary="Review finding", open_questions=["Confirm status"], recommended_reviewer="compliance"))
    captured = {}
    monkeypatch.setattr(escalation_agent, "save_case", lambda packet: captured.update(packet) or True)
    monkeypatch.setattr(escalation_agent, "notify_escalation", lambda packet: True)
    state = {**base_state, "needs_human_review": True, "risk_assessment": {"risk_level": "high", "rationale": "Override", "triggers": ["Approval override"]}, "preliminary_risk": "high", "history": [{"question": "prior", "answer": "prior answer"}], "compliance_status": "passed"}
    out = escalation_agent.escalation_manager_node(state)
    assert out["escalation"]["escalation_id"] == "esc-req-test-1"
    assert captured["history"] == state["history"]
    assert captured["evidence"]
    assert captured["retry_count"] == 0
    assert out["escalation"]["notification_sent"] is True


def test_escalation_notification_failure_does_not_erase_case(monkeypatch, pii_safe, base_state):
    monkeypatch.setattr(escalation_agent, "_brief", lambda *_: escalation_agent.ReviewerBrief(summary="Review", open_questions=[], recommended_reviewer="legal"))
    monkeypatch.setattr(escalation_agent, "save_case", lambda _packet: True)
    monkeypatch.setattr(escalation_agent, "notify_escalation", lambda _packet: (_ for _ in ()).throw(RuntimeError()))
    state = {**base_state, "needs_human_review": True, "preliminary_risk": "high", "risk_assessment": {"risk_level": "high", "rationale": "Required", "triggers": ["Legal review"]}}
    assert escalation_agent.escalation_manager_node(state)["escalation"]["notification_sent"] is False


def test_escalation_persistence_failure_propagates(monkeypatch, pii_safe, base_state):
    monkeypatch.setattr(escalation_agent, "_brief", lambda *_: escalation_agent.ReviewerBrief(summary="Review", open_questions=[], recommended_reviewer="legal"))
    monkeypatch.setattr(escalation_agent, "save_case", lambda _packet: (_ for _ in ()).throw(RuntimeError()))
    state = {**base_state, "needs_human_review": True, "preliminary_risk": "high", "risk_assessment": {"risk_level": "high", "rationale": "Required", "triggers": ["Legal review"]}}
    with pytest.raises(RuntimeError):
        escalation_agent.escalation_manager_node(state)


def test_existing_escalation_is_reused_without_notification(monkeypatch, pii_safe, base_state):
    monkeypatch.setattr(escalation_agent, "_brief", lambda *_: escalation_agent.ReviewerBrief(summary="Review", open_questions=[], recommended_reviewer="legal"))
    packet = {"escalation_id": "esc-req-test-1", "request_id": "req-test-1", "status": "pending", "priority": "high", "recommended_reviewer": "legal", "summary": "Stored summary", "open_questions": [], "escalation_source": "risk"}
    monkeypatch.setattr(escalation_agent, "save_case", lambda _packet: False)
    monkeypatch.setattr(escalation_agent, "get_case", lambda _case_id: packet)
    monkeypatch.setattr(escalation_agent, "notify_escalation", lambda *_: pytest.fail("existing case must not send an automatic notification"))
    state = {**base_state, "needs_human_review": True, "preliminary_risk": "high", "risk_assessment": {"risk_level": "high", "rationale": "Required", "triggers": ["Review"]}}
    result = escalation_agent.escalation_manager_node(state)
    assert result["escalation"]["summary"] == "Stored summary"
    assert result["escalation"]["notification_sent"] is None


@pytest.mark.parametrize("decision,edited,expected", [("approved", None, None), ("rejected", None, None), ("edited", "  revised answer  ", "revised answer")])
def test_human_review_records_normalized_decision(monkeypatch, decision, edited, expected):
    payload = {"reviewer_id": " reviewer-1 ", "decision": decision}
    if edited is not None:
        payload["edited_answer"] = edited
    monkeypatch.setattr(escalation_agent, "interrupt", lambda _prompt: payload)
    captured = []
    monkeypatch.setattr(escalation_agent, "record_decision", lambda case_id, data: captured.append((case_id, data)))
    state = {"escalation": {"escalation_id": "esc-1", "priority": "high", "recommended_reviewer": "legal", "status": "pending"}}
    result = escalation_agent.human_review_node(state)
    assert captured[0][0] == "esc-1"
    assert captured[0][1]["reviewer_id"] == "reviewer-1"
    assert captured[0][1]["edited_answer"] == expected
    assert result["escalation"]["status"] == "reviewed"


@pytest.mark.parametrize("payload,message", [(None, "Invalid human review"), ({"reviewer_id": " ", "decision": "approved"}, "Authenticated reviewer"), ({"reviewer_id": "r", "decision": "edited"}, "Edited answer")])
def test_human_review_rejects_invalid_submissions(monkeypatch, payload, message):
    monkeypatch.setattr(escalation_agent, "interrupt", lambda _prompt: payload)
    with pytest.raises(ValueError, match=message):
        escalation_agent.human_review_node({"escalation": {"escalation_id": "esc-1", "priority": "high"}})


def test_human_review_requires_persistent_case():
    with pytest.raises(ValueError, match="Missing persistent"):
        escalation_agent.human_review_node({"escalation": {}})

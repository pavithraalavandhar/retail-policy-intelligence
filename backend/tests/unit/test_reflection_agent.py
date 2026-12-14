from types import SimpleNamespace

from app.agent import reflection_agent


def test_reflection_revises_plan_and_increments_once(monkeypatch, pii_safe, base_state):
    revised = SimpleNamespace(reflection_analysis="SQL can supply the missing vendor status.", route="sql", document_question=None, sql_question="Retrieve vendor status", reason="Use structured record", retry_recommended=True)
    monkeypatch.setattr(reflection_agent, "structured_predict", lambda *_a, **_k: revised)
    state = {**base_state, "quality_scores": {"passed": False}, "compliance_status": "failed", "assessment": {"blocking_information": ["Missing record"]}}
    result = reflection_agent.reflection_node(state)
    assert result["retry_count"] == 1
    assert result["route"] == "sql"
    assert result["current_plan"]["sql_question"] == "Retrieve vendor status"
    assert result["query"] if "query" in result else state["query"]


def test_reflection_does_not_retry_after_limit(monkeypatch, base_state):
    called = []
    monkeypatch.setattr(reflection_agent, "structured_predict", lambda *_a, **_k: called.append(1))
    result = reflection_agent.reflection_node({**base_state, "retry_count": 1})
    assert called == []
    assert "limit" in result["reflection_analysis"].lower()


def test_reflection_rejects_unchanged_plan(monkeypatch, pii_safe, base_state):
    revised = SimpleNamespace(reflection_analysis="Try again", route="rag", document_question=base_state["current_plan"]["document_question"], sql_question=None, reason="Same query", retry_recommended=True)
    monkeypatch.setattr(reflection_agent, "structured_predict", lambda *_a, **_k: revised)
    result = reflection_agent.reflection_node(base_state)
    assert "Retry rejected" in result["reflection_analysis"]
    assert "retry_count" not in result


def test_reflection_provider_error_does_not_reserve_retry(monkeypatch, pii_safe, base_state):
    monkeypatch.setattr(reflection_agent, "structured_predict", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError()))
    result = reflection_agent.reflection_node(base_state)
    assert result["node_errors"][0]["error"] == "RuntimeError"
    assert "retry_count" not in result


def test_reflection_can_switch_rag_to_hybrid(monkeypatch, pii_safe, base_state):
    revised = SimpleNamespace(reflection_analysis="Need records too", route="hybrid", document_question="Policy requirements", sql_question="Vendor records", reason="Add SQL evidence", retry_recommended=True)
    monkeypatch.setattr(reflection_agent, "structured_predict", lambda *_a, **_k: revised)
    result = reflection_agent.reflection_node(base_state)
    assert result["current_plan"]["route"] == "hybrid"
    assert result["retry_count"] == 1

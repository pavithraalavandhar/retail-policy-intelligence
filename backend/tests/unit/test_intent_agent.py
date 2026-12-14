from app.agent import intent_agent
from app.models.intent import IntentAnalysis


def analysis(**overrides):
    data = dict(status="allowed", standalone_query="What are the retention rules?", route="rag", document_question="Retention rules", sql_question=None, reason="Policy interpretation", preliminary_risk="low")
    data.update(overrides)
    return IntentAnalysis(**data)


def test_intent_node_builds_rag_plan(monkeypatch, pii_safe, sample_query):
    monkeypatch.setattr(intent_agent, "classify_intent", lambda _q, _h: analysis(standalone_query=sample_query, document_question=sample_query))
    result = intent_agent.intent_node({"query": sample_query, "history": []})
    assert result["input_status"] == "allowed"
    assert result["current_plan"]["route"] == "rag"
    assert result["current_plan"]["sql_question"] is None


def test_intent_node_preserves_medium_risk_and_hybrid_plan(monkeypatch, pii_safe):
    monkeypatch.setattr(intent_agent, "classify_intent", lambda *_: analysis(route="hybrid", document_question="Policy requirements", sql_question="Vendor record", preliminary_risk="medium"))
    result = intent_agent.intent_node({"query": "Assess onboarding", "history": [{"question": "prior"}]})
    assert result["route"] == "hybrid"
    assert result["preliminary_risk"] == "medium"
    assert result["current_plan"]["sql_question"] == "Vendor record"


def test_intent_node_sql_route(monkeypatch, pii_safe):
    monkeypatch.setattr(intent_agent, "classify_intent", lambda *_: analysis(route="sql", document_question=None, sql_question="List approved vendors"))
    assert intent_agent.intent_node({"query": "List vendors"})["current_plan"]["route"] == "sql"


def test_intent_node_rejects_structured_rejection_without_plan(monkeypatch, pii_safe):
    rejected = analysis(status="out_of_scope", standalone_query="", route=None, document_question=None, sql_question=None, preliminary_risk=None)
    monkeypatch.setattr(intent_agent, "classify_intent", lambda *_: rejected)
    result = intent_agent.intent_node({"query": "weather"})
    assert result["input_status"] == "out_of_scope"
    assert result["current_plan"] == {}


def test_intent_node_fails_closed_on_llm_or_schema_error(monkeypatch, pii_safe):
    def fail(*_):
        raise RuntimeError("provider unavailable")
    monkeypatch.setattr(intent_agent, "classify_intent", fail)
    result = intent_agent.intent_node({"query": "question"})
    assert result["routing_error"] == "RuntimeError"


def test_intent_analysis_enforces_route_questions():
    import pytest
    with pytest.raises(ValueError):
        analysis(route="hybrid", sql_question=None)


def test_classification_passes_only_recent_context(monkeypatch):
    class Fake:
        def invoke(self, messages):
            import json
            return json.loads(messages[1][1])
    monkeypatch.setattr(intent_agent, "get_structured_llm", lambda: Fake())
    response = intent_agent.classify_intent("follow-up", [{"question": str(i)} for i in range(6)])
    assert len(response["history"]) == 4

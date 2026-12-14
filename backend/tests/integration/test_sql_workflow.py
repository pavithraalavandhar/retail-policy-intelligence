import pytest

from app.agent import intent_agent, retrieval_agent
from app.graph import agent_graph
from app.models.intent import IntentAnalysis
from app.retrieval import sql_retriever


@pytest.mark.parametrize("query", [
    "SELECT vendor_id FROM vendors",
    "WITH candidates AS (SELECT vendor_id FROM vendors) SELECT vendor_id FROM candidates",
])
def test_sql_validator_accepts_read_only_select(query):
    assert sql_retriever.validate_sql(query).upper().startswith(("SELECT", "WITH"))


@pytest.mark.parametrize("query", [
    "INSERT INTO vendors(vendor_id) VALUES (1)",
    "UPDATE vendors SET approval_status='Approved'",
    "DELETE FROM vendors",
    "DROP TABLE vendors",
    "SELECT 1; DELETE FROM vendors",
])
def test_sql_validator_rejects_mutations(query):
    with pytest.raises(Exception):
        sql_retriever.validate_sql(query)


def test_sql_node_returns_structured_zero_rows(monkeypatch, base_state):
    from app.agent import retrieval_agent
    base_state.update(route="sql", current_plan={"route": "sql", "sql_question": "vendor that does not exist"})
    monkeypatch.setattr(retrieval_agent, "sql_search", lambda _q: {"results": [], "row_count": 0})
    monkeypatch.setattr(retrieval_agent, "assess_and_draft", lambda *_: {"draft_answer": "No records [SQL]", "evidence_sufficient": True, "quality_scores": {"passed": True}, "quality_review_reasons": []})
    result = retrieval_agent.retrieval_node(base_state)
    assert result["sql"]["results"] == [] and result["sql_error"] is None


def test_compiled_graph_routes_sql_intent_to_sql_retriever(monkeypatch, pii_safe):
    monkeypatch.setattr(agent_graph, "traced", lambda *_a, **_k: lambda fn: fn)
    monkeypatch.setattr(agent_graph, "output", lambda _state: {"final_response": {"status": "completed"}})
    monkeypatch.setattr(intent_agent, "classify_intent", lambda *_: IntentAnalysis(status="allowed", standalone_query="How many approved vendors?", route="sql", document_question=None, sql_question="Count approved vendors", reason="Structured lookup", preliminary_risk="low"))
    calls = []
    monkeypatch.setattr(retrieval_agent, "sql_search", lambda question: (calls.append(question) or {"results": [{"count": 2}], "row_count": 1}))
    monkeypatch.setattr(retrieval_agent, "assess_and_draft", lambda *_: {"draft_answer": "There are two [SQL]", "evidence_sufficient": True, "quality_scores": {"passed": True, "confidence": .9}, "quality_review_reasons": []})
    result = agent_graph.build_graph().invoke({"request_id": "sql-route", "query": "How many approved vendors?", "history": [], "retry_count": 0, "quality_scores": {}, "assessment": {}, "evidence_sufficient": False, "plan_history": [], "node_errors": []})
    assert result["route"] == "sql" and calls == ["Count approved vendors"]

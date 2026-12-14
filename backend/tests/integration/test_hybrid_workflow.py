from app.agent import intent_agent, retrieval_agent
from app.graph import agent_graph
from app.models.intent import IntentAnalysis


def test_hybrid_workflow_retrieves_both_evidence_types(monkeypatch, base_state, sample_document, sample_sql):
    base_state.update(route="hybrid", current_plan={"route": "hybrid", "document_question": "policy", "sql_question": "vendor records"})
    calls = []
    monkeypatch.setattr(retrieval_agent, "hybrid_search", lambda dq, sq, k: (calls.append((dq, sq, k)) or {"documents": [sample_document], "sql": sample_sql}))
    monkeypatch.setattr(retrieval_agent, "assess_and_draft", lambda state, _result: {"draft_answer": "Policy requires review; record is approved [D1, SQL]", "evidence_sufficient": True, "quality_scores": {"passed": True}, "quality_review_reasons": []})
    out = retrieval_agent.retrieval_node(base_state)
    assert out["documents"] and out["sql"]["results"]
    assert "Policy requires" in out["draft_answer"]


def test_hybrid_incomplete_source_is_error(monkeypatch, base_state, sample_document):
    base_state.update(route="hybrid", current_plan={"route": "hybrid", "document_question": "policy", "sql_question": "vendor records"})
    monkeypatch.setattr(retrieval_agent, "hybrid_search", lambda *_: {"documents": [sample_document], "sql": None})
    out = retrieval_agent.retrieval_node(base_state)
    assert out["sql_error"] == "NoSQLResult"


def test_compiled_graph_routes_hybrid_intent_to_both_retrievers(monkeypatch, pii_safe, sample_document, sample_sql):
    monkeypatch.setattr(agent_graph, "traced", lambda *_a, **_k: lambda fn: fn)
    monkeypatch.setattr(agent_graph, "output", lambda _state: {"final_response": {"status": "completed"}})
    monkeypatch.setattr(intent_agent, "classify_intent", lambda *_: IntentAnalysis(status="allowed", standalone_query="Does vendor V001 meet its policy?", route="hybrid", document_question="Onboarding policy", sql_question="Vendor V001 compliance records", reason="Compare policy with record", preliminary_risk="low"))
    calls = []
    monkeypatch.setattr(retrieval_agent, "hybrid_search", lambda dq, sq, k: (calls.append((dq, sq)) or {"documents": [sample_document], "sql": sample_sql}))
    monkeypatch.setattr(retrieval_agent, "assess_and_draft", lambda *_: {"draft_answer": "Policy and record are evidence [D1, SQL]", "evidence_sufficient": True, "quality_scores": {"passed": True, "confidence": .9}, "quality_review_reasons": []})
    result = agent_graph.build_graph().invoke({"request_id": "hybrid-route", "query": "Does vendor V001 meet its policy?", "history": [], "retry_count": 0, "quality_scores": {}, "assessment": {}, "evidence_sufficient": False, "plan_history": [], "node_errors": []})
    assert result["route"] == "hybrid"
    assert calls == [("Onboarding policy", "Vendor V001 compliance records")]

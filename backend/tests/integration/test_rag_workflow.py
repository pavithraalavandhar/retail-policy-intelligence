from app.graph import agent_graph


def test_graph_runs_rag_path_without_sql(monkeypatch, base_state):
    monkeypatch.setattr(agent_graph, "traced", lambda *_a, **_k: lambda fn: fn)
    calls = {"sql": 0, "rag": 0}
    monkeypatch.setattr(agent_graph, "intent_node", lambda _s: {"input_status": "allowed", "query": base_state["query"], "route": "rag", "current_plan": base_state["current_plan"], "preliminary_risk": "low"})
    def retrieve(state):
        calls["rag"] += 1
        return {"documents": base_state["documents"], "sql": None, "route": "rag", "quality_scores": {"passed": True, "confidence": .9}, "evidence_sufficient": True, "draft_answer": base_state["draft_answer"]}
    monkeypatch.setattr(agent_graph, "retrieval_node", retrieve)
    monkeypatch.setattr(agent_graph, "output", lambda _s: {"final_response": {"status": "completed", "answer": "grounded", "retry_count": 0}, "task_completed": True})
    monkeypatch.setattr(agent_graph, "evaluate_quality", lambda **_kw: calls.update(sql=calls["sql"] + 1))
    result = agent_graph.build_graph().invoke({"query": base_state["query"], "request_id": "rag-test", "retry_count": 0})
    assert calls["rag"] == 1 and calls["sql"] == 0
    assert result["final_response"]["status"] == "completed"


def test_actual_retrieval_node_uses_rag_and_evaluation(monkeypatch, base_state, sample_document):
    from app.agent import retrieval_agent
    calls = []
    monkeypatch.setattr(retrieval_agent, "fusion_search", lambda query, k: (calls.append((query, k)) or [sample_document]))
    monkeypatch.setattr(retrieval_agent, "assess_and_draft", lambda *_: {"draft_answer": "Source [D1]", "evidence_sufficient": True, "quality_scores": {"passed": True}, "quality_review_reasons": []})
    out = retrieval_agent.retrieval_node(base_state)
    assert calls and out["quality_scores"]["passed"]

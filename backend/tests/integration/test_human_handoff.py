from app.graph import agent_graph


def test_graph_routes_mandatory_review_to_escalation_then_pending(monkeypatch, base_state):
    monkeypatch.setattr(agent_graph, "traced", lambda *_a, **_k: lambda fn: fn)
    seen = []
    monkeypatch.setattr(agent_graph, "intent_node", lambda _s: {"input_status": "allowed", "query": base_state["query"], "route": "rag", "current_plan": base_state["current_plan"], "preliminary_risk": "high"})
    monkeypatch.setattr(agent_graph, "retrieval_node", lambda _s: {"route": "rag", "documents": base_state["documents"], "draft_answer": base_state["draft_answer"], "quality_scores": {"passed": True}, "evidence_sufficient": True})
    monkeypatch.setattr(agent_graph, "compliance_node", lambda _s: {"compliance_status": "failed", "assessment": {"mandatory_human_review": True, "review_reason": "Legal review"}})
    monkeypatch.setattr(agent_graph, "escalation_manager_node", lambda _s: (seen.append("escalation") or {"escalation": {"escalation_id": "esc-handoff", "status": "pending_human_review"}}))
    monkeypatch.setattr(agent_graph, "human_review_node", lambda _s: {"needs_human_review": True})
    monkeypatch.setattr(agent_graph, "output", lambda _s: {"final_response": {"status": "pending_human_review", "escalation_id": "esc-handoff"}, "task_completed": False})
    state = {"request_id": "handoff", "query": base_state["query"], "retry_count": 0, "assessment": {}, "quality_scores": {}, "evidence_sufficient": False, "plan_history": [], "node_errors": []}
    result = agent_graph.build_graph().invoke(state)
    assert seen == ["escalation"]
    assert result["final_response"]["escalation_id"] == "esc-handoff"


def test_risk_failure_triggers_review(monkeypatch, pii_safe, base_state):
    from app.agent import risk_agent
    monkeypatch.setattr(risk_agent, "structured_predict", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError()))
    result = risk_agent.risk_node({**base_state, "compliance_status": "passed"})
    assert result["needs_human_review"] is True

"""Exercise the compiled graph and real agents with deterministic provider boundaries."""

from app.agent import compliance_agent, escalation_agent, intent_agent, reflection_agent, retrieval_agent, risk_agent
from app.graph import agent_graph


def _run(monkeypatch, base_state, outcomes):
    monkeypatch.setattr(agent_graph, "traced", lambda *_a, **_k: lambda fn: fn)
    counts = {name: 0 for name in ("intent", "retrieval", "quality", "compliance", "reflection", "risk", "compose", "escalation")}
    plans = []

    def classify(_question, _history):
        counts["intent"] += 1
        return intent_agent.IntentAnalysis(status="allowed", standalone_query=base_state["query"], route="rag", document_question="initial", sql_question=None, reason="Policy lookup", preliminary_risk="medium")
    monkeypatch.setattr(intent_agent, "classify_intent", classify)

    def retrieve(query, _top_k):
        counts["retrieval"] += 1
        plans.append(query)
        return [{"id": f"d{counts['retrieval']}", "text": outcomes[counts["retrieval"] - 1]["evidence"]}]
    monkeypatch.setattr(retrieval_agent, "fusion_search", retrieve)

    def answer_and_evaluate(_state, _retrieval):
        counts["quality"] += 1
        case = outcomes[counts["quality"] - 1]
        return {"draft_answer": case["answer"] + " [D1]", "evidence_sufficient": case["quality"], "quality_scores": {"relevance": .9 if case["quality"] else .2, "faithfulness": .9 if case["quality"] else .2, "confidence": .9 if case["quality"] else .3, "passed": case["quality"], "failure_reasons": [] if case["quality"] else ["insufficient evidence"]}, "quality_review_reasons": [] if case["quality"] else ["insufficient evidence"]}
    monkeypatch.setattr(retrieval_agent, "assess_and_draft", answer_and_evaluate)

    def validate_compliance(*_args, **_kwargs):
        counts["compliance"] += 1
        passed = outcomes[counts["compliance"] - 1]["compliance"]
        return compliance_agent.ComplianceAssessment(policy_validation="passed" if passed else "failed", findings=[], policy_issues=[], missing_information=[], blocking_information=[] if passed else ["Required clause unavailable"], mandatory_human_review=False, review_reason="", risk_upgrade_required=False, rationale="Policy evaluation completed")
    monkeypatch.setattr(compliance_agent, "structured_predict", validate_compliance)

    def replan(*_args, **_kwargs):
        counts["reflection"] += 1
        return reflection_agent.RevisedPlan(reflection_analysis="Target the missing policy clause", route="rag", document_question="revised question", sql_question=None, reason="Narrow retrieval to missing clause", retry_recommended=True)
    monkeypatch.setattr(reflection_agent, "structured_predict", replan)

    def decide_risk(*_args, **_kwargs):
        counts["risk"] += 1
        needs_review = outcomes[-1].get("review", False)
        return risk_agent.Verdict(risk_level="medium", rationale="The assessment is read-only", requires_review=needs_review, review_reason="Evidence remains unresolved" if needs_review else "")
    monkeypatch.setattr(risk_agent, "structured_predict", decide_risk)
    monkeypatch.setattr(escalation_agent, "_brief", lambda *_: escalation_agent.ReviewerBrief(summary="Review unresolved evidence", open_questions=["Confirm policy applicability"], recommended_reviewer="compliance"))
    monkeypatch.setattr(escalation_agent, "save_case", lambda _packet: (counts.__setitem__("escalation", counts["escalation"] + 1) or True))
    monkeypatch.setattr(escalation_agent, "notify_escalation", lambda _packet: True)
    monkeypatch.setattr(agent_graph, "human_review_node", lambda _state: {})
    monkeypatch.setattr(agent_graph, "validate_output", lambda response, _state: response)
    monkeypatch.setattr(agent_graph, "compose_node", lambda state: (counts.__setitem__("compose", counts["compose"] + 1) or {"final_response": {"status": "pending_human_review" if state.get("needs_human_review") else "completed", "retry_count": state.get("retry_count", 0), "citations": []}}))

    result = agent_graph.build_graph().invoke({"request_id": "retry-test", "session_id": "s", "query": base_state["query"], "history": [], "user_id": "test-user", "user_roles": ["compliance"], "retry_count": 0, "quality_scores": {}, "assessment": {}, "compliance_status": "pending", "evidence_sufficient": False, "plan_history": [], "node_errors": []})
    return result, counts, plans


def test_retry_success_routing_and_exact_invocations(monkeypatch, pii_safe, base_state):
    results = [{"quality": False, "compliance": False, "evidence": "weak", "answer": "uncertain"}, {"quality": True, "compliance": True, "evidence": "sufficient policy", "answer": "validated"}]
    result, counts, plans = _run(monkeypatch, base_state, results)
    assert counts == {"intent": 1, "retrieval": 2, "quality": 2, "compliance": 2, "reflection": 1, "risk": 1, "compose": 1, "escalation": 0}
    assert result["retry_count"] == 1
    assert plans == ["initial", "revised question"]
    assert result["final_response"]["status"] == "completed"
    assert result["final_response"]["retry_count"] == 1


def test_retry_failure_routes_to_review_and_stops(monkeypatch, pii_safe, base_state):
    results = [{"quality": False, "compliance": False, "evidence": "weak", "answer": "uncertain"}, {"quality": False, "compliance": False, "evidence": "still weak", "answer": "uncertain", "review": True}]
    result, counts, plans = _run(monkeypatch, base_state, results)
    assert counts["intent"] == 1 and counts["reflection"] == 1
    assert counts["retrieval"] == 2 and counts["quality"] == 2 and counts["compliance"] == 2
    assert result["retry_count"] == 1
    assert result["final_response"]["status"] == "pending_human_review"
    assert plans == ["initial", "revised question"]



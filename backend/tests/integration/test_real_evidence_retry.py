"""Exercise the compiled graph and real agents with deterministic provider boundaries."""

from app.agent import compliance_agent, escalation_agent, intent_agent, reflection_agent, retrieval_agent, risk_agent
from app.graph import agent_graph
from app.retrieval import evidence_answer
from app.evaluation import quality


def _run(monkeypatch, base_state, outcomes):
    monkeypatch.setattr(agent_graph, "traced", lambda *_a, **_k: lambda fn: fn)
    counts = {name: 0 for name in ("intent", "retrieval", "quality", "compliance", "reflection", "risk", "compose", "escalation")}
    plans = []
    events = []
    scores = []

    def classify(_question, _history):
        counts["intent"] += 1
        events.append("intent")
        return intent_agent.IntentAnalysis(status="allowed", standalone_query=base_state["query"], route="rag", document_question="initial", sql_question=None, reason="Policy lookup", preliminary_risk="medium")
    monkeypatch.setattr(intent_agent, "classify_intent", classify)

    def retrieve(query, _top_k):
        counts["retrieval"] += 1
        events.append("retrieval")
        plans.append(query)
        return [{"id": f"d{counts['retrieval']}", "text": outcomes[counts["retrieval"] - 1]["evidence"]}]
    monkeypatch.setattr(retrieval_agent, "fusion_search", retrieve)

    def draft(*_args, **kwargs):
        events.append("draft")
        case = outcomes[counts["retrieval"] - 1]
        assert case["evidence"] in kwargs["evidence"]
        return evidence_answer.Draft(answer=case["answer"] + " [D1]", sufficient=case["quality"])
    monkeypatch.setattr(evidence_answer, "structured_predict", draft)
    monkeypatch.setattr(quality, "get_quality_thresholds", lambda: {"relevance": .8, "faithfulness": .8, "confidence": .8})
    def judge(*_args, **kwargs):
        counts["quality"] += 1
        events.append("quality")
        case = outcomes[counts["quality"] - 1]
        assert case["evidence"] in kwargs["evidence"]
        assert case["answer"] in kwargs["answer"]
        score = .95 if counts["quality"] == 1 else .91
        scores.append(score)
        return quality.QualityJudgment(relevance=score, faithfulness=score, confidence=score, explanation="Grounded limited or complete answer")
    monkeypatch.setattr(quality, "structured_predict", judge)

    def validate_compliance(*_args, **_kwargs):
        counts["compliance"] += 1
        events.append("compliance")
        passed = outcomes[counts["compliance"] - 1]["compliance"]
        return compliance_agent.ComplianceAssessment(policy_validation="passed" if passed else "failed", findings=[], policy_issues=[], missing_information=[], blocking_information=[] if passed else ["Required clause unavailable"], mandatory_human_review=False, review_reason="", risk_upgrade_required=False, rationale="Policy evaluation completed")
    monkeypatch.setattr(compliance_agent, "structured_predict", validate_compliance)

    def replan(*_args, **_kwargs):
        counts["reflection"] += 1
        events.append("reflection")
        return reflection_agent.RevisedPlan(reflection_analysis="Target the missing policy clause", route="rag", document_question="revised question", sql_question=None, reason="Narrow retrieval to missing clause", retry_recommended=True)
    monkeypatch.setattr(reflection_agent, "structured_predict", replan)

    def decide_risk(*_args, **_kwargs):
        counts["risk"] += 1
        events.append("risk")
        needs_review = outcomes[-1].get("review", False)
        return risk_agent.Verdict(risk_level="medium", rationale="The assessment is read-only", requires_review=needs_review, review_reason="Evidence remains unresolved" if needs_review else "")
    monkeypatch.setattr(risk_agent, "structured_predict", decide_risk)
    monkeypatch.setattr(escalation_agent, "_brief", lambda *_: escalation_agent.ReviewerBrief(summary="Review unresolved evidence", open_questions=["Confirm policy applicability"], recommended_reviewer="compliance"))
    monkeypatch.setattr(escalation_agent, "save_case", lambda _packet: (counts.__setitem__("escalation", counts["escalation"] + 1) or True))
    monkeypatch.setattr(escalation_agent, "notify_escalation", lambda _packet: True)
    monkeypatch.setattr(agent_graph, "human_review_node", lambda _state: {})
    monkeypatch.setattr(agent_graph, "validate_output", lambda response, _state: response)
    original_compose = agent_graph.compose_node
    def compose(state):
        counts["compose"] += 1
        events.append("compose")
        return original_compose(state)
    monkeypatch.setattr(agent_graph, "compose_node", compose)

    result = agent_graph.build_graph().invoke({"request_id": "retry-test", "session_id": "s", "query": base_state["query"], "history": [], "user_id": "test-user", "user_roles": ["compliance"], "retry_count": 0, "quality_scores": {}, "assessment": {}, "compliance_status": "pending", "evidence_sufficient": False, "plan_history": [], "node_errors": []})
    assert events == ["intent", "retrieval", "draft", "quality", "compliance", "reflection", "retrieval", "draft", "quality", "compliance", "risk", "compose"]
    assert scores == [.95, .91]
    assert result["quality_scores"]["confidence"] == .91
    assert result["quality_scores"]["passed"] is outcomes[-1]["quality"]
    return result, counts, plans


def test_real_evidence_retry_success(monkeypatch, pii_safe, base_state):
    results = [{"quality": False, "compliance": False, "evidence": "weak", "answer": "uncertain"}, {"quality": True, "compliance": True, "evidence": "sufficient policy", "answer": "validated"}]
    result, counts, plans = _run(monkeypatch, base_state, results)
    assert counts == {"intent": 1, "retrieval": 2, "quality": 2, "compliance": 2, "reflection": 1, "risk": 1, "compose": 1, "escalation": 0}
    assert result["retry_count"] == 1
    assert plans == ["initial", "revised question"]
    assert result["final_response"]["status"] == "completed"
    assert result["final_response"]["citations"][0]["document_id"] == "d2"
    assert result["final_response"]["retry_count"] == 1


def test_real_evidence_retry_failure(monkeypatch, pii_safe, base_state):
    results = [{"quality": False, "compliance": False, "evidence": "weak", "answer": "uncertain"}, {"quality": False, "compliance": False, "evidence": "still weak", "answer": "uncertain", "review": True}]
    result, counts, plans = _run(monkeypatch, base_state, results)
    assert counts["intent"] == 1 and counts["reflection"] == 1
    assert counts["retrieval"] == 2 and counts["quality"] == 2 and counts["compliance"] == 2
    assert result["retry_count"] == 1
    assert result["final_response"]["status"] == "pending_human_review"
    assert counts["escalation"] == 1
    assert result["final_response"]["retry_count"] == 1
    assert plans == ["initial", "revised question"]



from types import SimpleNamespace

import pytest

from app.graph import agent_graph


@pytest.mark.parametrize("status", ["out_of_scope", "harmful_request", "prompt_injection_suspected", "unauthorized_or_confidential_request", "clarification_required", "unsupported_lookup"])
def test_graph_output_rejected_inputs_are_guarded(monkeypatch, pii_safe, status):
    monkeypatch.setattr(agent_graph, "validate_output", lambda response, _state: response)
    result = agent_graph.output({"input_status": status})
    assert result["final_response"]["status"] == "rejected"
    assert result["final_response"]["reason"] == status


def test_graph_final_handles_all_terminal_shapes():
    assert agent_graph.final({"final_response": {"answer": "done"}})["answer"] == "done"
    assert agent_graph.final({"routing_error": "RuntimeError"})["status"] == "unverified"
    pending = agent_graph.final({"needs_human_review": True, "escalation": {"escalation_id": "e1", "status": "pending_human_review"}, "retry_count": 1, "quality_scores": {"passed": False, "confidence": .3}, "effective_retrieval_route": "hybrid"})
    assert pending["status"] == "pending_human_review" and pending["route"] == "hybrid" and pending["retry_count"] == 1
    assert agent_graph.final({})["status"] == "unverified"


def test_graph_output_calls_composer_and_adds_metadata(monkeypatch, pii_safe, base_state):
    monkeypatch.setattr(agent_graph, "compose_node", lambda state: {"final_response": {"status": "completed", "answer": "ok", "citations": []}, "task_completed": True})
    monkeypatch.setattr(agent_graph, "validate_output", lambda response, _state: response)
    out = agent_graph.output({**base_state, "compliance_status": "pending", "route": "rag"})
    assert out["final_response"]["retry_count"] == 0
    assert out["final_response"]["quality_scores"]["confidence"] == .9


@pytest.mark.parametrize("score", [False, None])
def test_graph_output_does_not_publish_failed_quality(monkeypatch, pii_safe, base_state, score):
    monkeypatch.setattr(agent_graph, "compose_node", lambda _state: {"final_response": {"status": "unverified", "answer": "no"}, "task_failed": True})
    monkeypatch.setattr(agent_graph, "validate_output", lambda response, _state: response)
    result = agent_graph.output({**base_state, "quality_scores": {"passed": score}, "compliance_status": "failed"})
    assert result["final_response"]["status"] == "unverified"


def test_graph_review_non_edit_decision_is_returned(monkeypatch, base_state):
    update = {"review_decision": {"decision": "approved"}}
    monkeypatch.setattr(agent_graph, "human_review_node", lambda _s: update)
    assert agent_graph.review(base_state) == update


def test_graph_review_edited_answer_revalidated(monkeypatch, pii_safe, base_state):
    monkeypatch.setattr(agent_graph, "human_review_node", lambda _s: {"review_decision": {"decision": "edited", "edited_answer": "Corrected [D1]"}})
    monkeypatch.setattr(agent_graph, "evaluate_quality", lambda **_kw: {"passed": True, "confidence": .9, "failure_reasons": []})
    monkeypatch.setattr(agent_graph, "compliance_node", lambda state, exact_review=False: {"compliance_status": "passed", "assessment": {"policy_validation": "passed"}})
    result = agent_graph.review(base_state)
    assert result["draft_answer"] == "Corrected [D1]" and result["compliance_status"] == "passed"


def test_graph_review_failed_edit_and_exception(monkeypatch, pii_safe, base_state):
    monkeypatch.setattr(agent_graph, "human_review_node", lambda _s: {"review_decision": {"decision": "edited", "edited_answer": "bad"}})
    monkeypatch.setattr(agent_graph, "evaluate_quality", lambda **_kw: {"passed": False, "failure_reasons": []})
    assert agent_graph.review(base_state)["draft_answer"] == ""
    monkeypatch.setattr(agent_graph, "evaluate_quality", lambda **_kw: (_ for _ in ()).throw(RuntimeError()))
    result = agent_graph.review(base_state)
    assert result["assessment_error"] == "RuntimeError"


def test_graph_build_and_config():
    built = agent_graph.build_graph()
    assert built is not None
    config = agent_graph.config("req-1")
    assert config["configurable"]["thread_id"] == "req-1"


def test_graph_run_agents_and_resume_preconditions(monkeypatch, pii_safe):
    class FakeGraph:
        def invoke(self, *_args, **_kwargs): return {"final_response": {"status": "unverified"}, "input_status": "allowed", "query": "resolved"}
    monkeypatch.setattr(agent_graph, "get_graph", lambda: FakeGraph())
    monkeypatch.setattr(agent_graph, "record_scores", lambda _state: None)
    monkeypatch.setattr(agent_graph, "final", lambda state: dict(state["final_response"]))
    result = agent_graph.run_agents("question", session_id="s", user_id="u")
    assert result["_resolved_query"] == "resolved"
    with pytest.raises(ValueError, match="No pending"):
        monkeypatch.setattr(agent_graph, "get_graph", lambda: SimpleNamespace(get_state=lambda _cfg: SimpleNamespace(next=[])))
        agent_graph._resume_review("req", {})


def test_get_graph_requires_durable_checkpoint_dsn(monkeypatch):
    monkeypatch.setattr(agent_graph, "_compiled_graph", None)
    monkeypatch.delenv("LANGGRAPH_CHECKPOINT_DSN", raising=False)
    with pytest.raises(RuntimeError, match="required"):
        agent_graph.get_graph()

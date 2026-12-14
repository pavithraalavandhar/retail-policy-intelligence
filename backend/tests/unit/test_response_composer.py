from app.agent import response_composer


def test_response_composer_builds_document_citation(pii_safe, base_state):
    result = response_composer.compose_node({**base_state, "compliance_status": "passed"})["final_response"]
    assert result["status"] == "completed"
    assert result["citations"][0]["evidence_id"] == "D1"
    assert "[D1]" not in result["answer"]
    assert result["confidence"] == 0.9


def test_response_composer_builds_sql_metadata(pii_safe, base_state, sample_sql):
    state = {**base_state, "route": "sql", "effective_retrieval_route": "sql", "documents": [], "sql": sample_sql, "draft_answer": "One vendor is approved [SQL]"}
    result = response_composer.compose_node({**state, "compliance_status": "passed"})["final_response"]
    assert result["structured_evidence"]["row_count"] == 1
    assert result["citations"][0]["source_type"] == "database"


def test_response_composer_unverified_without_validation(pii_safe, base_state):
    result = response_composer.compose_node({**base_state, "quality_scores": {"passed": False}, "compliance_status": "failed"})["final_response"]
    assert result["status"] == "unverified"
    assert result["citations"] == []


def test_response_composer_pending_handoff(pii_safe, base_state):
    result = response_composer.compose_node({**base_state, "needs_human_review": True, "escalation": {"escalation_id": "esc-1"}})["final_response"]
    assert result["status"] == "pending_human_review"
    assert result["escalation"]["escalation_id"] == "esc-1"


def test_answer_formatting_removes_inline_citation_marker():
    assert response_composer.format_answer("Policy applies [D1].") == "Policy applies."


def test_build_citations_ignores_invalid_document_label(base_state):
    citations = response_composer.build_citations({**base_state, "draft_answer": "Claim [D9]"})
    assert citations == []

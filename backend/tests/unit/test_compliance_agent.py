from types import SimpleNamespace

from app.agent import compliance_agent


def test_compliance_requires_evidence_and_draft(base_state):
    result = compliance_agent.compliance_node({**base_state, "documents": [], "draft_answer": ""})
    assert result["compliance_status"] == "failed"
    assert result["assessment"]["blocking_information"]


def test_compliance_validates_citations_and_returns_status(monkeypatch, pii_safe, base_state):
    assessment = SimpleNamespace(policy_validation="passed", findings=[], policy_issues=[], missing_information=[], blocking_information=[], mandatory_human_review=False, review_reason="", risk_upgrade_required=False, rationale="Correct", model_dump=lambda: {"policy_validation": "passed", "findings": [], "policy_issues": [], "missing_information": [], "blocking_information": [], "mandatory_human_review": False, "review_reason": "", "risk_upgrade_required": False, "rationale": "Correct"})
    monkeypatch.setattr(compliance_agent, "structured_predict", lambda *_a, **_k: assessment)
    result = compliance_agent.compliance_node(base_state)
    assert result["compliance_status"] == "passed"


def test_compliance_rejects_invalid_finding_evidence(monkeypatch, pii_safe, base_state):
    finding = SimpleNamespace(status="satisfied", evidence_ids=["D99"])
    assessment = SimpleNamespace(policy_validation="passed", findings=[finding], policy_issues=[], missing_information=[], blocking_information=[], mandatory_human_review=False, review_reason="", risk_upgrade_required=False, rationale="Claim", model_dump=lambda: {"policy_validation": "passed", "findings": [{"status": finding.status, "evidence_ids": finding.evidence_ids}], "policy_issues": [], "missing_information": [], "blocking_information": [], "mandatory_human_review": False, "review_reason": "", "risk_upgrade_required": False, "rationale": "Claim"})
    monkeypatch.setattr(compliance_agent, "structured_predict", lambda *_a, **_k: assessment)
    result = compliance_agent.compliance_node(base_state)
    assert result["assessment"]["findings"][0]["status"] == "unknown"
    assert result["compliance_status"] == "failed"


def test_compliance_provider_exception_fails_closed(monkeypatch, pii_safe, base_state):
    monkeypatch.setattr(compliance_agent, "structured_predict", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError()))
    result = compliance_agent.compliance_node(base_state)
    assert result["compliance_status"] == "failed"
    assert result["assessment_error"] == "RuntimeError"


def test_hybrid_evidence_includes_document_and_database(sample_document, sample_sql):
    result = compliance_agent._build_evidence({"effective_retrieval_route": "hybrid", "documents": [sample_document], "sql": sample_sql})
    assert [entry["evidence_id"] for entry in result] == ["D1", "SQL"]

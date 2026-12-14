from app.agent import retrieval_agent


def test_rag_retrieval_calls_retriever_and_quality(monkeypatch, base_state, sample_document):
    monkeypatch.setattr(retrieval_agent, "fusion_search", lambda question, top_k: [sample_document])
    monkeypatch.setattr(retrieval_agent, "assess_and_draft", lambda state, result: {"draft_answer": "Policy says [D1]", "evidence_sufficient": True, "quality_scores": {"passed": True}, "quality_review_reasons": []})
    out = retrieval_agent.retrieval_node(base_state)
    assert out["documents"] == [sample_document]
    assert out["quality_scores"]["passed"] is True


def test_sql_zero_rows_is_valid(monkeypatch, base_state):
    base_state.update(route="sql", current_plan={"route": "sql", "sql_question": "missing vendor"})
    monkeypatch.setattr(retrieval_agent, "sql_search", lambda _q: {"results": [], "row_count": 0})
    monkeypatch.setattr(retrieval_agent, "assess_and_draft", lambda *_: {"draft_answer": "No records found [SQL]", "evidence_sufficient": True, "quality_scores": {"passed": True}, "quality_review_reasons": []})
    out = retrieval_agent.retrieval_node(base_state)
    assert out["sql"]["results"] == []
    assert out["sql_error"] is None


def test_hybrid_requires_both_sources(monkeypatch, base_state, sample_document, sample_sql):
    base_state.update(route="hybrid", current_plan={"route": "hybrid", "document_question": "policy", "sql_question": "records"})
    called = []
    monkeypatch.setattr(retrieval_agent, "hybrid_search", lambda *args: (called.append(args) or {"documents": [sample_document], "sql": sample_sql}))
    monkeypatch.setattr(retrieval_agent, "assess_and_draft", lambda *_: {"draft_answer": "Both sources [D1, SQL]", "evidence_sufficient": True, "quality_scores": {"passed": True}, "quality_review_reasons": []})
    out = retrieval_agent.retrieval_node(base_state)
    assert called and out["sql"] == sample_sql and out["documents"] == [sample_document]


def test_empty_rag_results_skip_answer_generation(monkeypatch, base_state):
    monkeypatch.setattr(retrieval_agent, "fusion_search", lambda *_: [])
    draft = monkeypatch.setattr(retrieval_agent, "assess_and_draft", lambda *_: (_ for _ in ()).throw(AssertionError("must not evaluate")))
    out = retrieval_agent.retrieval_node(base_state)
    assert out["retrieval_error"] == "NoPolicyEvidence"
    assert out["quality_scores"]["passed"] is False


def test_sql_failure_is_recorded(monkeypatch, base_state):
    base_state.update(route="sql", current_plan={"route": "sql", "sql_question": "records"})
    monkeypatch.setattr(retrieval_agent, "sql_search", lambda *_: (_ for _ in ()).throw(RuntimeError()))
    out = retrieval_agent.retrieval_node(base_state)
    assert out["sql_error"] == "RuntimeError"
    assert out["retry_count"] if "retry_count" in out else base_state["retry_count"] == 0


def test_invalid_hybrid_sql_shape_is_rejected(monkeypatch, base_state):
    base_state.update(route="hybrid", current_plan={"route": "hybrid", "document_question": "policy", "sql_question": "records"})
    monkeypatch.setattr(retrieval_agent, "hybrid_search", lambda *_: {"documents": [{"text": "x"}], "sql": {"row_count": 2}})
    out = retrieval_agent.retrieval_node(base_state)
    assert out["sql_error"] == "InvalidSQLRows"

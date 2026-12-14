import json
from types import SimpleNamespace

from app.evaluation import graph_evaluation, retrieval_evaluation


def test_retrieval_evaluation_rank_percentile_and_summary():
    case = {"id": "RP-001", "category": "Policy Interpretation", "source_document": "Policy.pdf", "page_number": 3}
    assert retrieval_evaluation.expected_family(case) == "document"
    assert retrieval_evaluation.expected_pdfs(case) == ["Policy.pdf"]
    hits = [{"filename": "Other.pdf"}, {"metadata": {"file_name": "Policy.pdf", "page_number": 3}}]
    assert retrieval_evaluation.rank_of_expected(hits, ["Policy.pdf"], 3) == 2
    assert retrieval_evaluation.percentile([], 95) == 0
    assert retrieval_evaluation.percentile([1, 3, 2], 95) == 3
    stats = retrieval_evaluation.summarise([{"family_ok": True, "expected_risk": "high", "predicted_risk": "low", "doc_rank": 2, "page_rank": None, "sql_ok": True, "route_s": .1, "retr_s": .2}])
    assert stats["route_family_accuracy"] == 1 and stats["high_risk_miss_rate"] == 1
    assert stats["sql_execution_rate"] == 1 and stats["retrieval_mrr"] == .5


def test_retrieval_evaluation_run_uses_retrievers_and_writes_temp_report(monkeypatch, tmp_path):
    cases = [{"id": "RP-001", "category": "Policy Interpretation", "question": "What policy?", "risk_level": "low", "expected_escalation": False, "source_document": "Policy.pdf", "page_number": 2}]
    data = tmp_path / "cases.json"; data.write_text(json.dumps(cases))
    monkeypatch.setattr(retrieval_evaluation, "CASES_PATH", data)
    monkeypatch.setattr(retrieval_evaluation, "REPORT_DIR", tmp_path / "reports")
    monkeypatch.setattr(retrieval_evaluation, "fusion_search", lambda *_: [{"filename": "Policy.pdf", "page_number": 2}]) if hasattr(retrieval_evaluation, "fusion_search") else None
    from app.retrieval import rag_retriever, sql_retriever
    monkeypatch.setattr(rag_retriever, "fusion_search", lambda *_: [{"filename": "Policy.pdf", "page_number": 2}])
    monkeypatch.setattr(sql_retriever, "sql_search", lambda *_: {"results": []})
    from app.agent import intent_agent
    monkeypatch.setattr(intent_agent, "intent_node", lambda _s: {"input_status": "allowed", "preliminary_risk": "low", "current_plan": {"route": "rag", "document_question": "policy"}})
    monkeypatch.setattr("app.security.guardrails.mask_pii", lambda x: x)
    monkeypatch.setattr("app.security.guardrails.check_input", lambda _q: SimpleNamespace(allowed=True))
    report = retrieval_evaluation.run(limit=1)
    assert report["overall"]["cases"] == 1 and report["cases"][0]["doc_rank"] == 1
    assert list((tmp_path / "reports").glob("eval_*.json"))


def test_graph_evaluation_summary_metrics():
    rows = [
        {"escalated": True, "expected_escalation": True, "expected_risk": "high", "predicted_risk": "high", "family_ok": True, "seconds": .1, "retry_count": 1, "status": "pending", "error": None},
        {"escalated": False, "expected_escalation": True, "expected_risk": "critical", "predicted_risk": "low", "family_ok": False, "seconds": .3, "retry_count": 0, "status": "completed", "error": "X"},
    ]
    report = graph_evaluation.summarise(rows)
    assert report["escalation_recall"] == .5 and report["high_risk_miss_rate"] == .5
    assert report["retry_limit_violations"] == 0 and report["errors"] == 1
    assert graph_evaluation.summarise([])["cases"] == 0


def test_graph_evaluation_main_uses_fake_graph_and_temp_path(monkeypatch, tmp_path):
    case_file = tmp_path / "cases.json"
    case_file.write_text(json.dumps([{"id": "RP-1", "category": "Policy Interpretation", "question": "q", "risk_level": "low", "expected_escalation": False}]))
    monkeypatch.setattr(graph_evaluation, "CASES", case_file)
    monkeypatch.setattr(graph_evaluation, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr("app.graph.agent_graph.run_agents", lambda _q: {"status": "completed", "route": "rag", "risk_level": "low", "retry_count": 0})
    monkeypatch.setattr("sys.argv", ["graph_evaluation", "--limit", "1"])
    graph_evaluation.main()
    assert list((tmp_path / "reports").glob("graph_eval_*.json"))

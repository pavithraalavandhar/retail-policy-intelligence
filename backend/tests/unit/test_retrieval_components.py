"""Behavioral tests for evidence synthesis and retrieval adapters."""

from types import SimpleNamespace

import pytest

from app.retrieval import evidence_answer, hybrid_retriever, rag_retriever, sql_retriever


def _draft(answer="Answer grounded in policy [D1]", sufficient=True):
    return evidence_answer.Draft(answer=answer, sufficient=sufficient)


def test_evidence_answer_sufficient_and_quality_pass(monkeypatch, pii_safe, sample_document):
    captured = {}
    monkeypatch.setattr(evidence_answer, "structured_predict", lambda _schema, _prompt, **kw: (captured.update(kw) or _draft()))
    monkeypatch.setattr(evidence_answer, "evaluate_quality", lambda *args: {"passed": True, "confidence": .91, "failure_reasons": []})
    result = evidence_answer.assess_and_draft({"query": "policy?", "current_plan": {"route": "rag"}}, {"documents": [sample_document]})
    assert result["evidence_sufficient"] is True and result["quality_scores"]["passed"] is True
    assert "[D1]" in captured["evidence"] and captured["question"] == "policy?"


def test_high_confidence_cannot_override_insufficient_draft(monkeypatch, pii_safe, sample_document):
    monkeypatch.setattr(evidence_answer, "structured_predict", lambda *_a, **_k: _draft(sufficient=False))
    monkeypatch.setattr(evidence_answer, "evaluate_quality", lambda *_a: {"passed": True, "confidence": .99, "failure_reasons": []})
    result = evidence_answer.assess_and_draft({"query": "q", "current_plan": {"route": "rag"}}, {"documents": [sample_document]})
    assert result["quality_scores"]["confidence"] == .99
    assert result["evidence_sufficient"] is False and result["quality_scores"]["passed"] is False


@pytest.mark.parametrize(("route", "result", "reason"), [
    ("rag", {"documents": []}, "policy evidence"),
    ("hybrid", {"documents": [{"text": "policy"}], "sql": None}, "SQL evidence"),
    ("sql", {"sql": {"row_count": 0}}, "SQL evidence"),
    ("unknown", {}, "Invalid retrieval route"),
])
def test_missing_or_invalid_required_evidence_short_circuits(monkeypatch, pii_safe, route, result, reason):
    monkeypatch.setattr(evidence_answer, "structured_predict", lambda *_a, **_k: pytest.fail("must not draft"))
    out = evidence_answer.assess_and_draft({"query": "q", "current_plan": {"route": route}}, result)
    assert not out["evidence_sufficient"] and reason in " ".join(out["quality_review_reasons"])


def test_valid_zero_row_sql_can_be_evaluated(monkeypatch, pii_safe):
    observed = {}
    monkeypatch.setattr(evidence_answer, "structured_predict", lambda _s, _p, **kw: (observed.update(kw) or _draft("No records were returned [SQL]")))
    monkeypatch.setattr(evidence_answer, "evaluate_quality", lambda q, a, e: {"passed": True, "confidence": .88, "failure_reasons": []})
    result = evidence_answer.assess_and_draft({"query": "Any records?", "current_plan": {"route": "sql"}}, {"sql": {"results": [], "row_count": 0}})
    assert result["quality_scores"]["passed"] is True
    assert '"row_count": 0' in observed["evidence"]


def test_empty_answer_skips_independent_quality(monkeypatch, pii_safe, sample_document):
    monkeypatch.setattr(evidence_answer, "structured_predict", lambda *_a, **_k: _draft(""))
    monkeypatch.setattr(evidence_answer, "evaluate_quality", lambda *_a: pytest.fail("empty answer is not judged"))
    result = evidence_answer.assess_and_draft({"query": "q", "current_plan": {"route": "rag"}}, {"documents": [sample_document]})
    assert not result["quality_scores"]["passed"]
    assert any("empty answer" in r.lower() for r in result["quality_review_reasons"])


def test_independent_quality_failure_is_preserved(monkeypatch, pii_safe, sample_document):
    monkeypatch.setattr(evidence_answer, "structured_predict", lambda *_a, **_k: _draft())
    monkeypatch.setattr(evidence_answer, "evaluate_quality", lambda *_a: {"passed": False, "confidence": .3, "failure_reasons": ["faithfulness low"]})
    result = evidence_answer.assess_and_draft({"query": "q", "current_plan": {"route": "rag"}}, {"documents": [sample_document]})
    assert result["quality_scores"]["passed"] is False
    assert result["quality_review_reasons"] == ["faithfulness low"]


def test_quality_is_recomputed_for_both_attempts(monkeypatch, pii_safe, sample_document):
    quality_inputs = []
    drafts = iter([_draft("Initial uncertain [D1]", False), _draft("Supported retry [D1]", True)])
    monkeypatch.setattr(evidence_answer, "structured_predict", lambda *_a, **_k: next(drafts))
    monkeypatch.setattr(evidence_answer, "evaluate_quality", lambda q, a, e: (quality_inputs.append((q, a, e)) or {"passed": len(quality_inputs) == 2, "confidence": .4 if len(quality_inputs) == 1 else .9, "failure_reasons": [] if len(quality_inputs) == 2 else ["retry needed"]}))
    state = {"query": "q", "current_plan": {"route": "rag"}, "retry_count": 0}
    first = evidence_answer.assess_and_draft(state, {"documents": [sample_document]})
    state["retry_count"] = 1
    retry_doc = {**sample_document, "text": "Improved policy evidence"}
    second = evidence_answer.assess_and_draft(state, {"documents": [retry_doc]})
    assert first["quality_scores"]["passed"] is False
    assert second["quality_scores"]["passed"] is True
    assert len(quality_inputs) == 2 and "Improved policy evidence" in quality_inputs[1][2]


def test_unsuccessful_retry_keeps_quality_failed(monkeypatch, pii_safe, sample_document):
    monkeypatch.setattr(evidence_answer, "structured_predict", lambda *_a, **_k: _draft("A limited answer", False))
    monkeypatch.setattr(evidence_answer, "evaluate_quality", lambda *_a: {"passed": True, "confidence": .95, "failure_reasons": []})
    result = evidence_answer.assess_and_draft({"query": "q", "current_plan": {"route": "rag"}, "retry_count": 1}, {"documents": [sample_document]})
    assert result["evidence_sufficient"] is False and result["quality_scores"]["passed"] is False


def test_rag_fusion_search_maps_hits_and_filters_private_metadata(monkeypatch):
    node = SimpleNamespace(node_id="n1", metadata={"filename": "policy.pdf", "_secret": "omit", "page_number": 4}, get_content=lambda metadata_mode: "text")
    retriever = SimpleNamespace(retrieve=lambda question: [SimpleNamespace(node=node, score=.55)])
    monkeypatch.setattr(rag_retriever, "get_fusion_retriever", lambda k: retriever)
    result = rag_retriever.fusion_search(" question ", 3)
    assert result[0]["id"] == "n1" and result[0]["score"] == .55
    assert "_secret" not in result[0]["metadata"] and result[0]["page_number"] == 4
    with pytest.raises(ValueError):
        rag_retriever.fusion_search("  ")


def test_rag_bm25_loader_checks_identifier_and_converts_rows(monkeypatch):
    class Result:
        def mappings(self): return self
        def all(self): return [{"node_id": "n", "text": "content", "metadata_": {"filename": "x"}}, {"node_id": "empty", "text": " ", "metadata_": {}}]
    class Connection:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def execute(self, *_): return Result()
    class Engine:
        def connect(self): return Connection()
    class Node:
        node_id = "n"
        def set_content(self, value): self.content = value
    monkeypatch.setattr(rag_retriever, "get_settings", lambda: SimpleNamespace(vector_physical_table="docs_table"))
    monkeypatch.setattr(rag_retriever, "get_database_engine", lambda: Engine())
    monkeypatch.setattr(rag_retriever, "metadata_dict_to_node", lambda _meta: Node())
    assert len(rag_retriever.load_bm25_nodes()) == 1
    monkeypatch.setattr(rag_retriever, "get_settings", lambda: SimpleNamespace(vector_physical_table='bad"table'))
    with pytest.raises(ValueError): rag_retriever.load_bm25_nodes()


def test_rag_retriever_builder_and_cache_refresh(monkeypatch):
    monkeypatch.setattr(rag_retriever, "load_bm25_nodes", lambda: [object()])
    monkeypatch.setattr(rag_retriever.VectorStoreIndex, "from_vector_store", lambda **_kw: SimpleNamespace(as_retriever=lambda **_k: "semantic"))
    monkeypatch.setattr(rag_retriever, "get_read_vector_store", lambda: object())
    monkeypatch.setattr(rag_retriever, "get_embedding_model", lambda: object())
    monkeypatch.setattr(rag_retriever.BM25Retriever, "from_defaults", lambda **_kw: "bm25")
    monkeypatch.setattr(rag_retriever, "get_azure_llm", lambda: object())
    monkeypatch.setattr(rag_retriever, "QueryFusionRetriever", lambda **kw: kw)
    assert rag_retriever.build_fusion_retriever(10, 4)["similarity_top_k"] == 4
    for args in ((3, 4), (3, 0)):
        with pytest.raises(ValueError): rag_retriever.build_fusion_retriever(*args)
    with pytest.raises(ValueError): rag_retriever.get_fusion_retriever(21)
    rag_retriever._FUSION_CACHE[4] = "stale"
    rag_retriever.refresh_rag_retriever()
    assert not rag_retriever._FUSION_CACHE


def test_hybrid_retriever_runs_sources_and_handles_missing_and_errors(monkeypatch):
    monkeypatch.setattr(hybrid_retriever, "fusion_search", lambda *_: [{"text": "doc"}])
    monkeypatch.setattr(hybrid_retriever, "sql_search", lambda *_: {"results": [], "row_count": 0})
    result = hybrid_retriever.hybrid_search("policy", "record")
    assert result["documents"] and result["sql"]["row_count"] == 0
    result = hybrid_retriever.hybrid_search(" ", None)
    assert result["retrieval_error"] == "MissingEvidenceQuestion" and result["sql_error"] == "MissingEvidenceQuestion"
    monkeypatch.setattr(hybrid_retriever, "fusion_search", lambda *_: (_ for _ in ()).throw(RuntimeError()))
    assert hybrid_retriever.hybrid_search("policy", "record")["retrieval_error"] == "RuntimeError"


def test_sql_generation_and_execution_wrapper(monkeypatch):
    monkeypatch.setattr(sql_retriever, "get_sql_query_engine", lambda: SimpleNamespace(query=lambda q: SimpleNamespace(metadata={"sql_query": "SELECT vendor_id FROM vendors"})))
    assert "SELECT" in sql_retriever.generate_sql("vendors")
    with pytest.raises(ValueError): sql_retriever.generate_sql(" ")
    monkeypatch.setattr(sql_retriever, "generate_sql", lambda _q: "SELECT vendor_id FROM vendors")
    class Rows:
        def mappings(self): return self
        def all(self): return [{"vendor_id": n} for n in range(102)]
    class Conn:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def begin(self): return self
        def execute(self, *_args, **_kw): return Rows()
    class Engine:
        def connect(self): return Conn()
    monkeypatch.setattr(sql_retriever, "get_sql_engine", lambda: Engine())
    out = sql_retriever.sql_search("vendors")
    assert out["row_count"] == 100 and out["truncated"] is True

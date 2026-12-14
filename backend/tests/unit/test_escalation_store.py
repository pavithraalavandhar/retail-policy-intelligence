from contextlib import contextmanager

import pytest

from app.graph import escalation_store


class Result:
    def __init__(self, value=None, rows=None): self.value, self.rows = value, rows
    def scalar(self): return self.value
    def scalars(self): return self
    def all(self): return self.rows or []


class Conn:
    def __init__(self, results): self.results, self.calls = list(results), []
    def execute(self, statement, params=None):
        self.calls.append((str(statement), params))
        return self.results.pop(0) if self.results else Result()


def _tx(monkeypatch, conn):
    @contextmanager
    def transaction(): yield conn
    monkeypatch.setattr(escalation_store, "tx", transaction)


def test_save_get_and_list_case(monkeypatch):
    packet = {"escalation_id": "e1", "request_id": "r1", "status": "pending_human_review"}
    conn = Conn([Result("e1")]); _tx(monkeypatch, conn)
    assert escalation_store.save_case(packet) is True
    conn = Conn([Result({"request_id": "r1"})]); _tx(monkeypatch, conn)
    assert escalation_store.get_case("e1")["request_id"] == "r1"
    conn = Conn([Result(rows=[{"x": 1}])]); _tx(monkeypatch, conn)
    assert escalation_store.list_cases() == [{"x": 1}]
    conn = Conn([Result(rows=[{"x": 2}])]); _tx(monkeypatch, conn)
    assert escalation_store.list_cases("pending") == [{"x": 2}]


@pytest.mark.parametrize("decision", [
    {"decision": "bad", "reviewer_id": "u"},
    {"decision": "approved", "reviewer_id": " "},
    {"decision": "edited", "reviewer_id": "u", "edited_answer": " "},
])
def test_record_decision_rejects_invalid_input(monkeypatch, decision):
    with pytest.raises(ValueError): escalation_store.record_decision("e", decision)


def test_record_decision_updates_pending_case(monkeypatch):
    row = {"status": "pending_human_review", "request_id": "r", "decision": None}
    conn = Conn([Result(row), Result()]); _tx(monkeypatch, conn)
    updated = escalation_store.record_decision("e", {"decision": "approved", "reviewer_id": "reviewer"})
    assert updated["status"] == "reviewed" and updated["decision"]["reviewer_id"] == "reviewer"


def test_record_decision_replays_identical_but_rejects_conflict(monkeypatch):
    incoming = {"decision": "approved", "reviewer_id": "reviewer", "edited_answer": None}
    row = {"status": "reviewed", "decision": incoming}
    conn = Conn([Result(row)]); _tx(monkeypatch, conn)
    assert escalation_store.record_decision("e", incoming) == row
    conn = Conn([Result(row)]); _tx(monkeypatch, conn)
    with pytest.raises(ValueError, match="different"):
        escalation_store.record_decision("e", {"decision": "rejected", "reviewer_id": "reviewer"})


@pytest.mark.parametrize("row", [None, {"status": "open"}])
def test_record_decision_missing_or_wrong_status(monkeypatch, row):
    conn = Conn([Result(row)]); _tx(monkeypatch, conn)
    with pytest.raises((KeyError, ValueError)):
        escalation_store.record_decision("e", {"decision": "approved", "reviewer_id": "r"})


def test_save_review_result_validates_and_updates_both_records(monkeypatch):
    valid = {"request_id": "r", "answer": "final", "status": "reviewed"}
    for result in ({"status": "pending_human_review"}, {"status": "completed"}, {"request_id": "r"}):
        with pytest.raises(ValueError): escalation_store.save_review_result("e", result)
    row = {"status": "reviewed", "decision": {"decision": "approved"}, "request_id": "r", "session_id": "s"}
    conn = Conn([Result(row), Result(), Result()]); _tx(monkeypatch, conn)
    escalation_store.save_review_result("e", valid)
    assert len(conn.calls) == 3 and "UPDATE api_messages" in conn.calls[-1][0]


def test_save_review_result_requires_existing_reviewed_matching_case(monkeypatch):
    for row in (None, {"status": "pending_human_review", "request_id": "r"}, {"status": "reviewed", "decision": {}, "request_id": "other"}):
        _tx(monkeypatch, Conn([Result(row)]))
        with pytest.raises((KeyError, ValueError)):
            escalation_store.save_review_result("e", {"request_id": "r", "answer": "a", "status": "completed"})

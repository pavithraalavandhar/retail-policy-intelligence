
"""Shared deterministic fixtures for backend tests.

External providers and persistence are replaced at their boundaries. Tests never
load credentials intentionally or connect to a configured application database.
"""

import os
import sys
from pathlib import Path
from uuid import uuid4
from unittest.mock import MagicMock

import pytest

BACKEND = Path(__file__).resolve().parents[1]

if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

os.environ.setdefault("LANGFUSE_TRACING_ENABLED", "false")


def pytest_configure(config):
    """Use a project-local temporary directory to avoid Windows permission errors."""

    if config.option.basetemp is None:
        temp_root = BACKEND / ".pytest-temp"
        temp_root.mkdir(parents=True, exist_ok=True)

        config.option.basetemp = str(
            temp_root / uuid4().hex
        )


def pytest_collection_modifyitems(items):
    """Apply strict suite markers from the required directory layout."""
    for item in items:
        path = str(item.path).replace("\\", "/")
        marker = "unit" if "/tests/unit/" in path else "integration"
        item.add_marker(
            pytest.mark.unit if marker == "unit"
            else pytest.mark.integration
        )


@pytest.fixture
def pii_safe(monkeypatch):
    """Provide deterministic PII behavior without initializing Guardrails."""
    from app.security import guardrails

    safe = lambda value: value
    monkeypatch.setattr(guardrails, "mask_pii", safe)

    for module in tuple(sys.modules.values()):
        if (
            getattr(module, "__name__", "").startswith("app.")
            and hasattr(module, "mask_pii")
        ):
            monkeypatch.setattr(module, "mask_pii", safe)

    return monkeypatch


@pytest.fixture
def sample_query():
    return "What does the supplier compliance policy require?"


@pytest.fixture
def sample_document():
    return {
        "id": "node-1",
        "text": "Suppliers must complete due diligence before onboarding.",
        "filename": "Supplier Policy.pdf",
        "metadata": {
            "section_title": "Due diligence",
            "page_number": 3,
        },
    }


@pytest.fixture
def sample_sql():
    return {
        "results": [
            {
                "vendor_id": 1,
                "approval_status": "Approved",
            }
        ],
        "row_count": 1,
        "truncated": False,
    }


@pytest.fixture
def zero_row_sql():
    return {
        "results": [],
        "row_count": 0,
        "truncated": False,
    }


@pytest.fixture
def hybrid_evidence(sample_document, sample_sql):
    return {
        "documents": [sample_document],
        "sql": sample_sql,
    }


@pytest.fixture
def base_state(sample_query, sample_document, sample_sql):
    return {
        "request_id": "req-test-1",
        "session_id": "session-test-1",
        "user_id": "user-test",
        "user_roles": ["compliance"],
        "query": sample_query,
        "history": [],
        "route": "rag",
        "current_plan": {
            "route": "rag",
            "document_question": sample_query,
            "sql_question": None,
            "reason": "Policy question",
        },
        "preliminary_risk": "low",
        "documents": [sample_document],
        "sql": None,
        "draft_answer": (
            "Complete due diligence is required "
            "before onboarding. [D1]"
        ),
        "quality_scores": {
            "relevance": 0.9,
            "faithfulness": 0.9,
            "confidence": 0.9,
            "passed": True,
        },
        "evidence_sufficient": True,
        "assessment": {},
        "compliance_status": "pending",
        "retry_count": 0,
        "needs_human_review": False,
        "risk_assessment": {
            "risk_level": "low",
            "rationale": "Informational",
            "triggers": [],
        },
        "node_errors": [],
        "plan_history": [],
    }


@pytest.fixture
def deterministic_llm(monkeypatch):
    """Patch the shared structured prediction boundary."""
    from app import llm

    call = MagicMock()
    monkeypatch.setattr(llm, "structured_predict", call)

    return call


@pytest.fixture
def passed_quality():
    return {
        "relevance": 0.95,
        "faithfulness": 0.95,
        "confidence": 0.9,
        "passed": True,
        "failure_reasons": [],
    }


@pytest.fixture
def failed_quality():
    return {
        "relevance": 0.2,
        "faithfulness": 0.3,
        "confidence": 0.4,
        "passed": False,
        "failure_reasons": ["Below thresholds"],
    }


@pytest.fixture
def sufficient_evidence(sample_document):
    return {
        "documents": [sample_document],
        "sql": None,
        "evidence_sufficient": True,
    }


@pytest.fixture
def insufficient_evidence():
    return {
        "documents": [],
        "sql": None,
        "evidence_sufficient": False,
    }


@pytest.fixture
def passed_compliance():
    return {
        "policy_validation": "passed",
        "findings": [],
        "policy_issues": [],
        "missing_information": [],
        "blocking_information": [],
        "mandatory_human_review": False,
        "review_reason": "",
        "risk_upgrade_required": False,
        "rationale": "Validated",
    }


@pytest.fixture
def revised_retrieval_plan():
    return {
        "route": "hybrid",
        "document_question": "Applicable policy requirements",
        "sql_question": "Relevant vendor records",
        "reason": "Retrieve both needed evidence types",
    }


@pytest.fixture
def no_review_risk():
    return {
        "risk_level": "medium",
        "rationale": "Informational assessment",
        "requires_review": False,
        "review_reason": "",
    }


@pytest.fixture
def escalation_response():
    return {
        "escalation_id": "esc-test",
        "status": "pending_human_review",
        "priority": "high",
        "recommended_reviewer": "compliance",
    }

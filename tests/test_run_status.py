"""Tests for normalized workflow outcome states."""

from agent.status import derive_run_status


def test_success_requires_report_and_evidence():
    assert derive_run_status({"report": "answer", "retrieved_documents": [{"source": "log"}], "reflection": {"passed": True}}) == "success"


def test_failure_and_budget_statuses_are_explicit():
    assert derive_run_status({"report": "", "report_error": "provider failed"}) == "failed"
    assert derive_run_status({"report": "partial", "runtime": {"stop_reason": "budget_exhausted"}}) == "budget_exhausted"


def test_insufficient_evidence_and_partial_success_are_distinct():
    assert derive_run_status({"report": "", "retrieved_documents": []}) == "insufficient_evidence"
    assert derive_run_status({"report": "answer", "report_error": "retry exhausted", "retrieved_documents": [{"source": "log"}]}) == "partial_success"

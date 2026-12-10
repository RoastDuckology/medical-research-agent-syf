import urllib.error

from evaluation.metrics import evaluate_retrieval_case
from evaluation.evaluate_trustworthiness import _evidence_blob
from tools.arxiv_tool import ArxivTool
from tools.execution import execute_tool


def test_live_network_failure_reaches_retry(monkeypatch):
    calls = []
    def fail(*args, **kwargs):
        calls.append(1)
        raise urllib.error.URLError("timeout")
    monkeypatch.setattr("urllib.request.urlopen", fail)
    result = execute_tool(ArxivTool(), {"query": "stereo"})
    assert len(calls) == 2
    assert result["status"] == "transient_error"


def test_permission_error_not_retried(monkeypatch):
    def fail(*args, **kwargs):
        raise urllib.error.HTTPError("https://example.com", 403, "Forbidden", {}, None)
    monkeypatch.setattr("urllib.request.urlopen", fail)
    result = execute_tool(ArxivTool(), {"query": "stereo"})
    assert result["attempts"] == 1
    assert result["status"] == "permanent_error"


def test_ood_results_never_count_as_relevant():
    score = evaluate_retrieval_case({"no_relevant_expected": True}, [{"content": "irrelevant"}])
    assert score["false_positive"] == 1
    assert score["hit@5"] is None
    assert score["mrr"] is None


def test_recall_needs_enumerated_gold_and_counts_unique_evidence():
    docs = [{"filename": "a.pdf", "page_start": 2}, {"filename": "a.pdf", "page_start": 2}]
    score = evaluate_retrieval_case({"expected_sources": ["a.pdf"]}, docs)
    assert score["hit@5"] == 1
    assert score["recall@5"] is None
    score = evaluate_retrieval_case({"relevant_evidence": [{"source": "a.pdf", "page": 2}, {"source": "a.pdf", "page": 3}]}, docs)
    assert score["recall@5"] == 0.5


def test_wrong_pdf_cannot_satisfy_page_metric():
    score = evaluate_retrieval_case({"expected_sources": ["a.pdf"], "expected_pages": [2]}, [{"filename": "b.pdf", "page_start": 2}])
    assert score["pdf_page_hit"] == 0


def test_answer_is_not_its_own_evidence():
    assert "invented" not in _evidence_blob({"report": "invented", "retrieved_documents": []})

"""Exercise the actual LangGraph with scripted models and synthetic tools."""

import json

from langgraph.checkpoint.sqlite import SqliteSaver

from agent.autonomy.graph import build_autonomous_graph
from agent.autonomy.schemas import Limits
from test_autonomy import DOCUMENT, REF, FakeTools, ScriptedModel, call, review


def answer(identifier=None):
    return {"claims": [{"kind": "fact", "text": "Baseline needs further validation.",
                        "citations": [{"evidence_id": identifier or "E-" + REF,
                                       "quote": DOCUMENT["content"]}]}],
            "limitations": ["Synthetic evidence; no clinical claims."]}


def test_invalid_draft_is_repaired_then_reviewed(monkeypatch):
    monkeypatch.setenv("REPORT_PROTOCOL", "evidence_v1")
    model = ScriptedModel([call(), "ready", answer("invented"), answer(), review(planned=False)])
    result = build_autonomous_graph(model=model, tools=FakeTools()).invoke({"query": "baseline", "execution_mode": "react"})
    assert result["reflection"]["passed"]
    assert result["run_metrics"]["revisions"] == 1
    assert result["run_metrics"]["llm_calls"] == 5
    assert result["citation_validation"]["semantic_status"] == "model_reviewed_not_human_verified"
    assert "unknown_evidence" in json.dumps(model.inputs[3])
    assert "invented" not in result["report"]


def test_invalid_draft_never_reaches_model_review(monkeypatch):
    monkeypatch.setenv("REPORT_PROTOCOL", "evidence_v1")
    model = ScriptedModel([call(), "ready", answer("fake"), answer("fake"), review(planned=False)])
    result = build_autonomous_graph(model=model, tools=FakeTools()).invoke({"query": "baseline", "execution_mode": "react"})
    assert not result["reflection"]["passed"]
    assert result["run_metrics"]["stop_reason"] == "citation_validation_failed"
    assert len(model.inputs) == 4
    assert "Baseline needs" not in result["report"]


def test_schema_failure_is_bounded_by_request_budget(monkeypatch):
    monkeypatch.setenv("REPORT_PROTOCOL", "evidence_v1")
    model = ScriptedModel([call(), "not json", "not json"])
    result = build_autonomous_graph(model=model, tools=FakeTools(), limits=Limits(llm_calls=3, revisions=2)).invoke(
        {"query": "baseline", "execution_mode": "react"})
    assert not result["reflection"]["passed"]
    assert result["run_metrics"]["llm_calls"] == 3
    assert result["run_metrics"]["stop_reason"] == "llm_budget"
    assert len(model.inputs) == 3


def test_model_can_reject_semantically_wrong_but_structurally_valid_answer(monkeypatch):
    monkeypatch.setenv("REPORT_PROTOCOL", "evidence_v1")
    draft = answer()
    draft["claims"][0]["text"] = "Clinical success has been established."
    model = ScriptedModel([call(), "ready", draft, review("refuse", False)])
    result = build_autonomous_graph(model=model, tools=FakeTools()).invoke({"query": "baseline", "execution_mode": "react"})
    assert result["citation_validation"]["passed"]
    assert not result["reflection"]["passed"]
    assert "Clinical success" not in result["report"]


def test_resume_preserves_visible_evidence_snapshot(monkeypatch, tmp_path):
    monkeypatch.setenv("REPORT_PROTOCOL", "evidence_v1")
    model = ScriptedModel([call(), "ready", answer(), review(planned=False)])
    tools = FakeTools()
    config = {"configurable": {"thread_id": "evidence-resume"}}
    database = str(tmp_path / "checkpoint.sqlite3")
    with SqliteSaver.from_conn_string(database) as saver:
        graph = build_autonomous_graph(model=model, tools=tools, checkpointer=saver, interrupt_after=["draft"])
        state = graph.invoke({"query": "baseline", "execution_mode": "react"}, config)
        snapshot = state["evidence_records"]
    # A process/configuration change must not change the protocol for an existing run.
    monkeypatch.setenv("REPORT_PROTOCOL", "legacy")
    with SqliteSaver.from_conn_string(database) as saver:
        result = build_autonomous_graph(model=model, tools=tools, checkpointer=saver).invoke(None, config)
    assert result["evidence_records"] == snapshot
    assert result["reflection"]["passed"]
    assert result["run_metrics"]["report_protocol"] == "evidence_v1"
    assert len(tools.calls) == 1


def test_real_transport_telemetry_reaches_graph_metrics(monkeypatch):
    from llm.tool_chat import ToolChat
    monkeypatch.setenv("REPORT_PROTOCOL", "evidence_v1")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    responses = iter([call(), {"role": "assistant", "content": "ready"},
                      {"role": "assistant", "content": json.dumps(answer())},
                      {"role": "assistant", "content": json.dumps(review(planned=False))}])
    class Response:
        status_code = 200
        def __init__(self, message):
            self.message = message
        def json(self):
            return {"model": "observed-model", "id": "request-id", "choices": [
                {"message": self.message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}}
    monkeypatch.setattr("requests.post", lambda *a, **kw: Response(next(responses)))
    result = build_autonomous_graph(model=ToolChat(), tools=FakeTools()).invoke(
        {"query": "baseline", "execution_mode": "react"})
    assert result["run_metrics"]["llm_telemetry_complete"]
    assert result["run_metrics"]["llm_calls"] == 4
    assert result["run_metrics"]["llm_usage"]["total_tokens"] == 40
    assert result["run_metrics"]["llm_usage"]["actual_models"] == ["observed-model"]

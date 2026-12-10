"""Behavioral tests of bounded graph execution, recovery and persistence."""

import json
import time

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from agent.autonomy.graph import build_autonomous_graph
from agent.autonomy.schemas import Limits, ResearchPlan
from agent.autonomy.tools import ResearchTools, source_id


DOCUMENT = {"filename": "experiment.md", "source": "experiment.md", "chunk_index": 1,
            "content": "StereoVLA baseline requires further validation.", "memory_score": 0.9}
REF = source_id(DOCUMENT)


def plan():
    return {"goal": "Find evidence", "tasks": [{"id": "t1", "question": "StereoVLA baseline",
            "sources": ["local"], "depends_on": [], "completion_condition": "Find current baseline evidence"}]}


def review(action="accept", planned=True):
    return {"action": action, "issues": [] if action == "accept" else ["Need more evidence"],
            "missing_evidence": [], "task_statuses": ([{"id": "t1", "status": "complete", "evidence_refs": [REF]}] if planned else [])}


def call(query="StereoVLA", name="search_local_knowledge", args=None):
    return {"role": "assistant", "content": None, "tool_calls": [{"id": "call-1", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args if args is not None else {"query": query})}}]}


class ScriptedModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.inputs = []

    def complete(self, messages, tools=None, *, json_mode=False, before_request):
        before_request()
        self.inputs.append(messages)
        item = next(self.responses)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, dict) and "role" in item:
            return item
        return {"role": "assistant", "content": json.dumps(item) if isinstance(item, dict) else item}


class FakeTools(ResearchTools):
    def __init__(self, empty_first=False):
        self.calls = []
        self.empty_first = empty_first

    def execute(self, name, arguments, documents, deadline):
        self.calls.append((name, arguments))
        data = [] if self.empty_first and len(self.calls) == 1 else [{**DOCUMENT, "source_id": REF}]
        return {"status": "success" if data else "empty", "data": data, "attempts": 1,
                "retryable": False, "error": "", "has_more": False, "latency_seconds": 0.01}


def test_planned_agent_observes_empty_then_changes_query():
    model = ScriptedModel([plan(), call("first"), call("revised"), "ready",
                           "结论：需要进一步验证。file: experiment.md", review()])
    tools = FakeTools(empty_first=True)
    result = build_autonomous_graph(model=model, tools=tools).invoke({"query": "StereoVLA?", "execution_mode": "planned"})
    assert [args["query"] for _, args in tools.calls] == ["first", "revised"]
    assert result["reflection"]["passed"]
    assert result["run_metrics"]["llm_calls"] == 6
    assert result["run_metrics"]["tool_attempts"] == 2
    assert "empty" in json.dumps(model.inputs[2])


def test_duplicate_calls_are_not_executed_and_stop():
    model = ScriptedModel([call(), call(), call(), "partial answer", review(planned=False)])
    tools = FakeTools()
    result = build_autonomous_graph(model=model, tools=tools, limits=Limits(no_progress=2)).invoke(
        {"query": "StereoVLA", "execution_mode": "react"})
    assert len(tools.calls) == 1
    assert result["run_metrics"]["tool_calls"] == 3
    assert result["run_metrics"]["stop_reason"] == "no_progress"


def test_invalid_tool_and_arguments_never_execute():
    model = ScriptedModel([call(name="delete_file"), call(args={"query": "x", "command": "bad"})])
    tools = FakeTools()
    result = build_autonomous_graph(model=model, tools=tools, limits=Limits(tool_calls=2)).invoke(
        {"query": "StereoVLA", "execution_mode": "react"})
    assert not tools.calls
    assert result["run_metrics"]["tool_calls"] == 2
    assert not result["reflection"]["passed"]
    assert "无法" in result["report"]


def test_review_revises_only_within_limit():
    model = ScriptedModel([call(), "ready", "first draft", review("revise", False),
                           "second draft", review("revise", False)])
    result = build_autonomous_graph(model=model, tools=FakeTools()).invoke({"query": "StereoVLA", "execution_mode": "react"})
    assert result["run_metrics"]["revisions"] == 1
    assert "second draft" in result["report"]
    assert not result["reflection"]["passed"]


def test_review_replans_preserving_evidence_and_budget():
    model = ScriptedModel([plan(), call(), "ready", "first draft", review("replan"),
                           plan(), call("additional evidence"), "ready", "final draft", review()])
    result = build_autonomous_graph(model=model, tools=FakeTools()).invoke({"query": "Compare", "execution_mode": "planned"})
    assert result["run_metrics"]["replans"] == 1
    assert result["run_metrics"]["tool_calls"] == 2
    assert result["reflection"]["passed"]


def test_sqlite_resume_does_not_repeat_completed_tool(tmp_path):
    model = ScriptedModel([call(), "ready", "draft", review(planned=False)])
    tools = FakeTools()
    config = {"configurable": {"thread_id": "resume-test"}}
    database = str(tmp_path / "checkpoints.sqlite3")
    with SqliteSaver.from_conn_string(database) as saver:
        graph = build_autonomous_graph(model=model, tools=tools, checkpointer=saver, interrupt_after=["tool"])
        graph.invoke({"query": "StereoVLA", "execution_mode": "react"}, config)
        assert len(tools.calls) == 1
    with SqliteSaver.from_conn_string(database) as saver:
        graph = build_autonomous_graph(model=model, tools=tools, checkpointer=saver)
        result = graph.invoke(None, config)
    assert len(tools.calls) == 1
    assert result["reflection"]["passed"]


def test_request_budget_counts_failed_model_attempt():
    model = ScriptedModel([RuntimeError("provider unavailable")])
    result = build_autonomous_graph(model=model, tools=FakeTools()).invoke({"query": "x", "execution_mode": "planned"})
    assert result["run_metrics"]["llm_calls"] == 1
    assert result["report_error"]
    assert not result["reflection"]["passed"]


def test_invalid_dependency_plan_rejected():
    value = plan()
    value["tasks"][0]["depends_on"] = ["t1"]
    with pytest.raises(ValueError):
        ResearchPlan.model_validate(value)


def test_source_context_cannot_read_arbitrary_file():
    outcome = ResearchTools().execute("read_source_context", {"source_id": "C:/secret"}, [], time.time() + 10)
    assert outcome["status"] == "permanent_error"


def test_deadline_resume_stops_without_new_requests(tmp_path):
    model = ScriptedModel([call()])
    tools = FakeTools()
    config = {"configurable": {"thread_id": "expired"}}
    with SqliteSaver.from_conn_string(str(tmp_path / "checkpoints.sqlite3")) as saver:
        graph = build_autonomous_graph(model=model, tools=tools, checkpointer=saver, interrupt_after=["tool"])
        graph.invoke({"query": "x", "execution_mode": "react"}, config)
        runtime = dict(graph.get_state(config).values["runtime"])
        runtime["deadline"] = time.time() - 1
        graph.update_state(config, {"runtime": runtime}, as_node="tool")
        finished = build_autonomous_graph(model=model, tools=tools, checkpointer=saver).invoke(None, config)
    assert finished["run_metrics"]["stop_reason"] == "deadline"
    assert len(model.inputs) == 1

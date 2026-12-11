"""Regression tests for evaluation/execution separation."""

from evaluation import evaluate_end_to_end as evaluator


def test_offline_execution_does_not_read_expected_tool(monkeypatch):
    monkeypatch.setattr(
        evaluator,
        "planner_node",
        lambda state: {"task_type": "research", "selected_tools": ["arxiv"]},
    )
    monkeypatch.setattr(evaluator, "retrieve_documents", lambda *args, **kwargs: [])

    base = {"query": "search recent StereoVLA papers", "answerable": True}
    answer_a, state_a = evaluator._offline_answer({**base, "expected_tool": "arxiv"}, top_k=3)
    answer_b, state_b = evaluator._offline_answer({**base, "expected_tool": "local_rag"}, top_k=3)

    assert answer_a == answer_b
    assert state_a == state_b
    assert state_a["selected_tools"] == ["arxiv"]
    assert state_a["reasoning_trace"] == [
        {
            "action": "arxiv",
            "status": "not_executed",
            "observation": "offline evaluation does not execute external tools",
        }
    ]


def test_offline_external_tool_success_is_not_scored_as_success():
    state = {
        "execution_mode": "offline",
        "reasoning_trace": [{"action": "arxiv", "status": "not_executed"}],
        "research_results": [],
    }

    assert evaluator._tool_execution_status("arxiv", state) is None


def test_offline_execution_does_not_read_answerability_label(monkeypatch):
    monkeypatch.setattr(
        evaluator,
        "planner_node",
        lambda state: {"task_type": "research", "selected_tools": []},
    )
    monkeypatch.setattr(evaluator, "retrieve_documents", lambda *args, **kwargs: [])

    base = {"query": "summarize the local research notes"}
    answer_a, state_a = evaluator._offline_answer({**base, "answerable": True}, top_k=3)
    answer_b, state_b = evaluator._offline_answer({**base, "answerable": False}, top_k=3)

    assert answer_a == answer_b
    assert state_a == state_b

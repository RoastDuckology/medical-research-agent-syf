"""Tests for interactive chat service helpers."""

from agent.chat_service import ask_agent, format_chat_answer


def test_format_chat_answer_includes_report_reflection_and_trace():
    answer = format_chat_answer(
        {
            "report": "# Report\n\nDone.",
            "reflection": {"passed": False, "issues": ["missing source"]},
            "memory_records": [{"id": 1}],
            "reasoning_trace": [
                {"action": "arxiv", "observation": "1 results returned."}
            ],
        }
    )

    assert "# Report" in answer
    assert "质量检查" in answer
    assert "missing source" in answer
    assert "历史记忆" in answer
    assert "arxiv" in answer


def test_ask_agent_rejects_empty_query():
    try:
        ask_agent("  ")
    except ValueError as exc:
        assert "empty" in str(exc)
    else:
        raise AssertionError("Expected empty query to raise ValueError")


def test_stream_progress_forwards_resume_and_exposes_snapshots(monkeypatch):
    from agent.chat_service import ask_agent_with_progress
    seen = []
    def stream(state, **kwargs):
        seen.append((state, kwargs))
        yield "finalize", {}, {"report": "resumed", "run_id": "known", "runtime": {"next": "end"}}
    monkeypatch.setattr("agent.chat_service.stream_updates", stream)
    monkeypatch.setenv("MEMORY_WRITE_ENABLED", "0")
    events = list(ask_agent_with_progress("", mode="planned", run_id="known", resume=True))
    assert seen == [({}, {"mode": "planned", "run_id": "known", "resume": True})]
    assert events[1].state["report"] == "resumed"
    assert events[-1].kind == "final"

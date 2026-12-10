"""Interactive workbench contract tests, without external model requests."""
import json
from pathlib import Path

import pytest

from frontend.presentation import public_state


def test_public_snapshot_omits_provider_reasoning_and_memory():
    source = {"query": "test", "runtime": {"llm_calls": 2, "messages": [{"reasoning_content": "private"}]},
              "memory_records": [{"secret": "history"}], "retrieved_documents": [{"content": "evidence"}]}
    snapshot = public_state(source)
    assert "private" not in json.dumps(snapshot)
    assert "history" not in json.dumps(snapshot)
    source["retrieved_documents"][0]["content"] = "changed"
    assert snapshot["retrieved_documents"][0]["content"] == "evidence"


def test_demo_replay_and_filter_do_not_invoke_agent(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    def forbidden(*args, **kwargs):
        raise AssertionError("UI demo must not call the backend")
    monkeypatch.setattr("agent.chat_service.ask_agent_with_progress", forbidden)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "frontend" / "streamlit_app.py"))
    app.run(timeout=20)
    assert not app.exception
    next(b for b in app.button if b.label == "体验演示记录").click().run()
    assert not app.exception
    assert len(app.tabs) == 5
    assert app.session_state.runs["demo-synthetic"]["demo"]
    app.select_slider[0].set_value(0).run()
    assert not app.exception
    assert any("尚未生成" in m.value for m in app.markdown)
    app.select_slider[0].set_value(4).run()
    next(t for t in app.text_input if t.label == "筛选证据").set_value("no-match").run()
    assert any("没有匹配" in c.value for c in app.caption)


def test_live_form_forwards_mode_and_renders_state(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from agent.chat_service import ChatProgressEvent
    from frontend.presentation import demo_run
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    calls = []
    def stream(query, **kwargs):
        calls.append((query, kwargs))
        state = demo_run()["state"]
        yield ChatProgressEvent("final", "完成", "测试", state=state, answer=state["report"])
    monkeypatch.setattr("agent.chat_service.ask_agent_with_progress", stream)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "frontend" / "streamlit_app.py"))
    app.run(timeout=20)
    app.selectbox[0].set_value("react").run()
    app.text_area[0].set_value("test query")
    next(b for b in app.button if b.label == "开始研究").click().run()
    assert not app.exception
    assert calls[0][1]["mode"] == "react"
    assert len(calls) == 1
    app.run()
    assert len(calls) == 1  # Inspecting results must not repeat requests.

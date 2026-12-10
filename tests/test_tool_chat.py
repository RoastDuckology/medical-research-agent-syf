import requests
import pytest

from agent.autonomy.graph import BudgetExceeded
from llm.tool_chat import ToolChat


class Response:
    status_code = 200
    text = ""
    def json(self):
        return {"choices": [{"message": {"role": "assistant", "content": None,
                "tool_calls": [{"id": "one", "type": "function", "function": {"name": "search_arxiv", "arguments": "{}"}}]}}]}


def test_empty_primary_uses_counted_fallback(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    monkeypatch.setenv("LLM_MODEL", "primary")
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "fallback")
    seen, counted = [], []
    class Empty(Response):
        def json(self):
            return {"choices": [{"message": {"content": "", "reasoning_content": "unfinished"}}]}
    def post(url, **kwargs):
        seen.append(kwargs["json"]["model"])
        return Empty() if len(seen) == 1 else Response()
    def budget():
        counted.append(1)
        return 5
    monkeypatch.setattr("requests.post", post)
    assert ToolChat().complete([], before_request=budget)["tool_calls"]
    assert seen == ["primary", "fallback"]
    assert len(counted) == 2


def test_native_tool_calls_accepted_with_empty_text(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    seen = []
    def post(url, **kwargs):
        seen.append(kwargs)
        return Response()
    monkeypatch.setattr("requests.post", post)
    result = ToolChat().complete([{"role": "user", "content": "search"}], [{"type": "function"}], before_request=lambda: 5)
    assert result["tool_calls"][0]["id"] == "one"
    assert seen[0]["json"]["tool_choice"] == "auto"
    assert seen[0]["timeout"] <= 5


def test_retry_cannot_bypass_shared_budget(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    monkeypatch.setenv("LLM_RETRY_ATTEMPTS", "3")
    calls = []
    def fail(*args, **kwargs):
        calls.append(1)
        raise requests.Timeout()
    def budget():
        if calls:
            raise BudgetExceeded("llm_budget")
        return 5
    monkeypatch.setattr("requests.post", fail)
    with pytest.raises(BudgetExceeded):
        ToolChat().complete([], before_request=budget)
    assert len(calls) == 1

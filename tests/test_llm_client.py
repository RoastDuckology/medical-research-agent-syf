"""HTTP-boundary tests: real accounting semantics with no external requests."""

import json

import pytest
import requests

from llm.client import ChatCompletionClient, ProviderError, summarize_attempts
from llm.deepseek import DeepSeekLLM
from llm.tool_chat import ToolChat


class Response:
    def __init__(self, body=None, status=200, text=""):
        self.status_code, self.text = status, text
        self.body = body or {"model": "actual-model", "id": "req-1",
                             "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                             "choices": [{"finish_reason": "stop", "message": {"content": "done"}}]}

    def json(self):
        return self.body


def configure(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-credential")
    monkeypatch.setenv("LLM_MODEL", "requested-model")
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "fallback")
    monkeypatch.setenv("LLM_RETRY_ATTEMPTS", "2")
    monkeypatch.setenv("LLM_FAILURE_COOLDOWN_SECONDS", "0")
    monkeypatch.setattr("llm.client.time.sleep", lambda _: None)


def test_retry_usage_is_partial_and_private_content_never_enters_telemetry(monkeypatch):
    configure(monkeypatch)
    attempts = []
    def post(*args, **kwargs):
        attempts.append(kwargs)
        if len(attempts) == 1:
            raise requests.Timeout("secret from upstream")
        response = Response()
        response.body["choices"][0]["message"]["reasoning_content"] = "private model reasoning"
        return response
    monkeypatch.setattr("requests.post", post)
    client = ChatCompletionClient()
    result = client.complete([{"role": "user", "content": "private document"}])
    assert result.actual_model == "actual-model"
    summary = summarize_attempts(client.attempts)
    assert summary["http_attempts"] == 2
    assert summary["total_tokens"] is None
    assert summary["known_total_tokens"] == 20
    assert summary["unknown_total_tokens_requests"] == 1
    serialized = json.dumps(client.attempts)
    for sensitive in ("private model reasoning", "private document", "test-credential", "secret from upstream"):
        assert sensitive not in serialized


def test_auth_error_is_not_retried_or_echoed(monkeypatch):
    configure(monkeypatch)
    calls = []
    def post(*args, **kwargs):
        calls.append(1)
        return Response(status=401, text="Authorization: test-credential")
    monkeypatch.setattr("requests.post", post)
    client = ChatCompletionClient()
    with pytest.raises(ProviderError, match="HTTP 401") as error:
        client.complete([])
    assert len(calls) == 1
    assert "test-credential" not in str(error.value)
    assert client.attempts[0]["error_type"] == "http_401"


def test_missing_usage_is_unknown_not_zero(monkeypatch):
    configure(monkeypatch)
    monkeypatch.setattr("requests.post", lambda *a, **kw: Response({"choices": [{"message": {"content": "ok"}}]}))
    client = ChatCompletionClient()
    result = client.complete([])
    assert result.actual_model is None
    assert result.usage["total_tokens"] is None
    assert summarize_attempts(client.attempts)["total_tokens"] is None


def test_truncated_answer_is_not_a_successful_report(monkeypatch):
    configure(monkeypatch)
    response = Response()
    response.body["choices"][0]["finish_reason"] = "length"
    monkeypatch.setattr("requests.post", lambda *a, **kw: response)
    client = ChatCompletionClient()
    with pytest.raises(ProviderError, match="incomplete"):
        client.complete([])
    assert len(client.attempts) == 1
    assert client.attempts[0]["status"] == "failed"
    assert client.attempts[0]["usage"]["total_tokens"] == 20


def test_text_and_tool_adapters_share_transport_contract(monkeypatch):
    configure(monkeypatch)
    monkeypatch.setattr("requests.post", lambda *a, **kw: Response())
    text_model, chat_model = DeepSeekLLM(), ToolChat()
    assert text_model.generate("query") == "done"
    assert chat_model.complete([], before_request=lambda: 5)["content"] == "done"
    for model in (text_model, chat_model):
        assert model.last_attempts[0]["actual_model"] == "actual-model"
        assert summarize_attempts(model.last_attempts)["total_tokens"] == 20

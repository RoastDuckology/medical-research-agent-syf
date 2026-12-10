"""Configuration and API capability tests never contact a real provider."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from config.settings import get_settings
from llm.diagnostics import configuration_checks, probe_capabilities, run_checks


def configured():
    return replace(get_settings(), deepseek_api_key="synthetic-secret",
                   deepseek_base_url="https://example.org/v1", llm_model="test-model",
                   request_timeout=20, chunk_size=500, chunk_overlap=80,
                   llm_max_tokens=1200, retrieval_top_k=3)


@pytest.mark.parametrize("url", ["http://example.org", "https://user:secret@example.org",
                                  "https://example.org?key=secret", "not-a-url", "https://["])
def test_reject_unsafe_urls(url):
    checks = configuration_checks(replace(configured(), deepseek_base_url=url))
    assert not dict(checks)["HTTPS base URL without embedded credentials"]


def test_offline_does_not_create_client(monkeypatch, capsys):
    monkeypatch.setattr("llm.diagnostics.get_settings", configured)
    monkeypatch.setattr("llm.diagnostics.probe_capabilities", lambda *args: pytest.fail("network probe"))
    assert run_checks() == 0
    output = capsys.readouterr().out
    assert "synthetic-secret" not in output
    assert "Offline checks only" in output


def test_missing_key_blocks_probes():
    def forbidden(*args):
        pytest.fail("Client must not be constructed")
    assert probe_capabilities(replace(configured(), deepseek_api_key=""), forbidden)[0][1] is False


def test_tool_round_trip_and_request_limits():
    received = []

    class Client:
        def __init__(self, settings):
            assert settings.llm_retry_attempts == 1
            assert settings.llm_fallback_models == ()
            assert settings.llm_max_tokens <= 512

        def complete(self, messages, tools=None, **kwargs):
            received.append(list(messages))
            if len(received) == 1:
                return SimpleNamespace(message={"content": '{"ok":true}'})
            if len(received) == 2:
                return SimpleNamespace(message={"role": "assistant", "content": None,
                    "reasoning_content": "private-provider-field",
                    "tool_calls": [{"id": "call1", "type": "function", "function": {
                        "name": "diagnostic_echo", "arguments": '{"word":"ready"}'}}]})
            assert messages[-1]["tool_call_id"] == "call1"
            assert messages[-2]["reasoning_content"] == "private-provider-field"
            return SimpleNamespace(message={"content": "ready"})

    assert all(passed for _, passed in probe_capabilities(configured(), Client))
    assert len(received) == 3


def test_provider_error_is_not_exposed(monkeypatch, capsys):
    class Broken:
        def __init__(self, settings):
            pass

        def complete(self, *args, **kwargs):
            raise RuntimeError("synthetic-secret")

    results = probe_capabilities(configured(), Broken)
    monkeypatch.setattr("llm.diagnostics.get_settings", configured)
    monkeypatch.setattr("llm.diagnostics.probe_capabilities", lambda settings: results)
    assert run_checks(online=True) == 1
    assert "synthetic-secret" not in capsys.readouterr().out


def test_cli_check_does_not_import_agent(monkeypatch):
    import app
    import builtins
    original_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        assert name != "agent.chat_service"
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    monkeypatch.setattr("sys.argv", ["app.py", "--check"])
    monkeypatch.setattr("llm.diagnostics.run_checks", lambda **kwargs: 0)
    with pytest.raises(SystemExit) as exc:
        app.main()
    assert exc.value.code == 0

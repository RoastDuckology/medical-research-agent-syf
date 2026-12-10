"""Opt-in API probes with synthetic inputs and secret-free diagnostic output."""

from __future__ import annotations

import json
from dataclasses import replace
from urllib.parse import urlsplit

from config.settings import get_settings
from llm.client import ChatCompletionClient


def configuration_checks(settings) -> list[tuple[str, bool]]:
    """Validate required settings without returning credentials or local paths."""
    try:
        url = urlsplit(settings.deepseek_base_url)
        valid_url = bool(url.scheme == "https" and url.hostname
                         and not url.username and not url.password
                         and not url.query and not url.fragment)
        _ = url.port
    except ValueError:
        valid_url = False
    return [
        ("API key configured", bool(settings.deepseek_api_key)),
        ("HTTPS base URL without embedded credentials", valid_url),
        ("Model configured", bool(settings.llm_model)),
        ("Positive request timeout", settings.request_timeout > 0),
        ("Positive output budget", settings.llm_max_tokens > 0),
        ("Valid chunk size and overlap", 0 <= settings.chunk_overlap < settings.chunk_size),
        ("Positive retrieval limit", settings.retrieval_top_k > 0),
    ]


def probe_capabilities(settings, client_factory=ChatCompletionClient) -> list[tuple[str, bool]]:
    """Test JSON and a tool-result round trip with at most three HTTP requests.

    No fallback is allowed: a different model must not hide incompatibility of
    the selected model. The synthetic tool never accesses disk or the network.
    """
    if not all(passed for _, passed in configuration_checks(settings)):
        return [("Configuration required before API probes", False)]
    limited = replace(settings, llm_retry_attempts=1, llm_fallback_models=(),
                      llm_max_tokens=min(settings.llm_max_tokens, 512),
                      request_timeout=min(settings.request_timeout, 60))
    client = client_factory(limited)
    results = []
    try:
        reply = client.complete(
            [{"role": "user", "content": 'Return only this JSON object: {"ok":true}'}],
            json_mode=True)
        results.append(("JSON response", json.loads(reply.message.get("content", "")) == {"ok": True}))
    except Exception:
        # Provider responses and exception strings can contain sensitive data.
        results.append(("JSON response", False))

    tool = {"type": "function", "function": {
        "name": "diagnostic_echo", "description": "Return the supplied diagnostic word.",
        "parameters": {"type": "object", "properties": {"word": {"type": "string"}},
                       "required": ["word"], "additionalProperties": False}}}
    messages = [{"role": "user", "content":
                 "Call diagnostic_echo exactly once with word='ready'. After its result, reply ready."}]
    try:
        reply = client.complete(messages, [tool])
        calls = reply.message.get("tool_calls", [])
        valid = (len(calls) == 1 and bool(calls[0].get("id"))
                 and calls[0].get("function", {}).get("name") == "diagnostic_echo"
                 and json.loads(calls[0]["function"].get("arguments", "")) == {"word": "ready"})
        results.append(("Native tool selection and arguments", valid))
        if valid:
            # Preserve provider-required message fields privately for the round trip.
            messages.extend([reply.message, {"role": "tool", "tool_call_id": calls[0]["id"],
                                            "content": '{"word":"ready"}'}])
            final = client.complete(messages)
            passed = bool(str(final.message.get("content") or "").strip()) and not final.message.get("tool_calls")
            results.append(("Tool result round trip", passed))
        else:
            results.append(("Tool result round trip", False))
    except Exception:
        results.append(("Tool calling request", False))
    return results


def run_checks(*, online: bool = False) -> int:
    """Print safe checks; return nonzero when the configuration is not ready."""
    try:
        settings = get_settings()
        checks = configuration_checks(settings)
    except (ValueError, TypeError):
        print("FAIL: Invalid configuration value. Check numeric settings in .env.")
        return 1
    for name, passed in checks:
        print(f"{'PASS' if passed else 'FAIL'}: {name}")
    print("Credentials, provider response text and research data are not printed.")
    if not all(passed for _, passed in checks):
        print("Configure the project .env, not .env.example. No API requests were sent.")
        return 1
    if not online:
        print("Offline checks only. Use --check-api to opt into up to three paid API requests.")
        return 0
    print("Testing the configured model with synthetic inputs only.")
    checks = probe_capabilities(settings)
    for name, passed in checks:
        print(f"{'PASS' if passed else 'FAIL'}: {name}")
    if not all(passed for _, passed in checks):
        print("Check provider model access, balance, timeout, JSON mode and native tool calling support.")
    print("These probes do not measure research answer quality or external search availability.")
    return 0 if all(passed for _, passed in checks) else 1

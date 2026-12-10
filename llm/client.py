"""Shared chat transport with safe per-attempt telemetry and bounded retries."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable

import requests

from config.settings import get_settings


@dataclass(frozen=True)
class CompletionResult:
    message: dict
    actual_model: str | None
    request_id: str | None
    finish_reason: str | None
    usage: dict[str, int | None]


@dataclass
class RequestAttempt:
    requested_model: str
    status: str = "failed"
    actual_model: str | None = None
    request_id: str | None = None
    finish_reason: str | None = None
    http_status: int | None = None
    latency_seconds: float = 0.0
    error_type: str | None = None
    usage: dict = field(default_factory=dict)


class ProviderError(RuntimeError):
    """An intentionally sanitized error safe for logs and fallback reports."""


def candidate_models(primary: str, fallbacks: tuple[str, ...]) -> list[str]:
    return list(dict.fromkeys(model for model in (primary, *fallbacks) if model))


def chat_completions_endpoint(base_url: str) -> str:
    from urllib.parse import urlparse
    base = base_url.strip().rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1") or urlparse(base).hostname == "api.deepseek.com":
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _usage(payload: dict) -> dict[str, int | None]:
    raw = payload.get("usage")
    raw = raw if isinstance(raw, dict) else {}
    return {key: value if type(value := raw.get(key)) is int and value >= 0 else None
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")}


def summarize_attempts(attempts: list[dict]) -> dict:
    """Unknown usage stays unknown; partial totals are explicitly separate."""
    result = {"http_attempts": len(attempts),
              "successful_requests": sum(a.get("status") == "success" for a in attempts),
              "actual_models": sorted({a["actual_model"] for a in attempts if a.get("actual_model")})}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        values = [a.get("usage", {}).get(key) for a in attempts]
        known = [v for v in values if type(v) is int]
        result[key] = sum(known) if values and len(known) == len(values) else None
        result[f"known_{key}"] = sum(known)
        result[f"unknown_{key}_requests"] = len(values) - len(known)
    return result


class ChatCompletionClient:
    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self.attempts: list[dict] = []
        self.last_result: CompletionResult | None = None

    def complete(self, messages: list[dict], tools: list[dict] | None = None, *,
                 json_mode: bool = False, before_request: Callable[[], float] | None = None,
                 temperature: float = 0.1) -> CompletionResult:
        settings = self.settings
        self.attempts = []
        self.last_result = None
        if not settings.deepseek_api_key:
            raise ProviderError("DEEPSEEK_API_KEY is not configured.")
        endpoint = chat_completions_endpoint(settings.deepseek_base_url)
        last_error = "No configured model"
        for model in candidate_models(settings.llm_model, settings.llm_fallback_models):
            for attempt_index in range(max(1, settings.llm_retry_attempts)):
                # The callback runs before EVERY HTTP attempt, including fallback models.
                remaining = before_request() if before_request else settings.request_timeout
                if remaining <= 0:
                    raise ProviderError("Request deadline exhausted")
                payload = {"model": model, "messages": messages, "temperature": temperature,
                           "max_tokens": settings.llm_max_tokens, "stream": False}
                if tools:
                    payload.update(tools=tools, tool_choice="auto")
                if json_mode:
                    payload["response_format"] = {"type": "json_object"}
                record = RequestAttempt(requested_model=model)
                started = time.monotonic()
                retry = False
                switch_model = False
                try:
                    response = requests.post(
                        endpoint, json=payload,
                        headers={"Authorization": f"Bearer {settings.deepseek_api_key}",
                                 "Content-Type": "application/json"},
                        timeout=min(settings.request_timeout, remaining),
                    )
                    record.http_status = response.status_code
                    if response.status_code >= 400:
                        record.error_type = f"http_{response.status_code}"
                        last_error = f"Provider HTTP {response.status_code}"
                        switch_model = response.status_code == 404 or (
                            response.status_code == 400 and "model_not_found" in response.text.lower())
                        retry = response.status_code in {408, 429, 500, 502, 503, 504}
                        if not (switch_model or retry):
                            raise ProviderError(last_error)
                    else:
                        body = response.json()
                        choice = body["choices"][0]
                        message = choice["message"]
                        record.usage = _usage(body)
                        record.actual_model = body.get("model") if isinstance(body.get("model"), str) else None
                        record.request_id = body.get("id") if isinstance(body.get("id"), str) else None
                        record.finish_reason = choice.get("finish_reason")
                        if not isinstance(message, dict):
                            raise ValueError("Invalid message")
                        if record.finish_reason in {"length", "content_filter"}:
                            record.error_type = "incomplete_completion"
                            raise ProviderError("Provider returned an incomplete completion")
                        if not (str(message.get("content") or "").strip() or message.get("tool_calls")):
                            record.error_type = "empty_completion"
                            last_error = "Provider returned an empty message"
                            switch_model = True
                        else:
                            # Protocol-required reasoning is private message state, never telemetry.
                            clean = {k: v for k, v in message.items()
                                     if k in {"role", "content", "tool_calls", "reasoning_content"}}
                            clean.setdefault("role", "assistant")
                            record.status = "success"
                            self.last_result = CompletionResult(clean, record.actual_model, record.request_id,
                                                                record.finish_reason, record.usage)
                            return self.last_result
                except (requests.RequestException, KeyError, IndexError, ValueError, TypeError) as exc:
                    record.error_type = type(exc).__name__
                    last_error = f"Provider request failed ({type(exc).__name__})"
                    retry = True
                finally:
                    record.latency_seconds = time.monotonic() - started
                    self.attempts.append(asdict(record))
                if switch_model:
                    break
                if retry and attempt_index + 1 < max(1, settings.llm_retry_attempts):
                    time.sleep(min(0.5, remaining / 10))
                    continue
                raise ProviderError(last_error)
        raise ProviderError(last_error)

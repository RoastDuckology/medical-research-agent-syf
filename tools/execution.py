"""Shared tool recovery protocol for deterministic and autonomous workflows."""

from __future__ import annotations

import time
import urllib.error

from tools.base import ToolPermanentError, ToolTransientError


def classify_network_error(exc: Exception) -> Exception:
    if isinstance(exc, urllib.error.HTTPError):
        status = exc.code
        cls = ToolTransientError if status in {408, 429, 500, 502, 503, 504} else ToolPermanentError
        return cls(f"HTTP {status}")
    if isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError, OSError)):
        return ToolTransientError(f"Network error ({type(exc).__name__})")
    return ToolPermanentError(f"Tool error ({type(exc).__name__})")


def execute_tool(tool, arguments: dict, *, max_attempts: int = 2, deadline: float | None = None) -> dict:
    started = time.monotonic()
    attempts = 0
    status, data, error = "permanent_error", [], ""
    while attempts < max_attempts:
        if deadline is not None and time.time() >= deadline:
            status, error = "budget_exhausted", "Run deadline reached"
            break
        attempts += 1
        try:
            call_arguments = dict(arguments)
            if deadline is not None and "timeout" in call_arguments:
                call_arguments["timeout"] = max(0.1, min(float(call_arguments["timeout"]), deadline - time.time()))
            data = tool.run(**call_arguments)
            status = "success" if data else "empty"
            error = ""
            break
        except ToolTransientError as exc:
            status, error = "transient_error", str(exc)
        except ToolPermanentError as exc:
            status, error = "permanent_error", str(exc)
            break
        except Exception as exc:
            status, error = "permanent_error", f"Tool execution failed ({type(exc).__name__})"
            break
    return {"status": status, "data": data, "error": error, "attempts": attempts,
            "retryable": status == "transient_error", "has_more": False,
            "latency_seconds": time.monotonic() - started}

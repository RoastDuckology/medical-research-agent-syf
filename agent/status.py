"""Normalize workflow outcomes for CLI, Web, and evaluation consumers."""

from __future__ import annotations

from typing import Any, Literal


RunStatus = Literal[
    "success",
    "partial_success",
    "insufficient_evidence",
    "failed",
    "cancelled",
    "budget_exhausted",
]


def derive_run_status(state: dict[str, Any]) -> RunStatus:
    """Derive one stable outcome without hiding report or reflection details."""

    runtime = state.get("runtime", {}) or {}
    stop_reason = str(runtime.get("stop_reason", ""))
    if stop_reason in {"budget_exhausted", "deadline", "max_wall_time", "max_tool_calls"}:
        return "budget_exhausted"
    if stop_reason in {"cancelled", "canceled"}:
        return "cancelled"

    report = str(state.get("report", "")).strip()
    report_error = str(state.get("report_error", "")).strip()
    evidence = bool(state.get("retrieved_documents") or state.get("research_results"))
    reflection = state.get("reflection", {}) or {}
    validation = state.get("citation_validation", {}) or {}

    if report_error and not report:
        return "failed"
    if not report or (not evidence and not report_error):
        return "insufficient_evidence"
    if report_error or reflection.get("passed") is False or validation.get("passed") is False:
        return "partial_success"
    return "success"


"""High-level workflow entry point."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
import os

from agent.graph import build_graph
from agent.state import ResearchState
from agent.status import derive_run_status


def invoke(state: ResearchState, *, mode: str | None = None, run_id: str | None = None, resume: bool = False) -> ResearchState:
    """Run the minimal LangGraph workflow with the provided state."""

    selected = resolve_mode(state, mode)
    if resume or selected != "fixed":
        from agent.autonomy.runner import invoke_run
        result = invoke_run({**state, "execution_mode": selected}, run_id=run_id, resume=resume)
        result["run_status"] = derive_run_status(result)
        return result
    graph = build_graph()
    result = graph.invoke(state)
    result["run_status"] = derive_run_status(result)
    return result


def stream_updates(state: ResearchState, *, mode: str | None = None, run_id: str | None = None,
                   resume: bool = False) -> Iterator[tuple[str, dict[str, Any], ResearchState]]:
    """Stream LangGraph node updates while reconstructing the final state."""

    selected = resolve_mode(state, mode)
    if resume or selected != "fixed":
        from agent.autonomy.runner import stream_run
        for node_name, update, current_state in stream_run(
            {**state, "execution_mode": selected}, run_id=run_id, resume=resume
        ):
            current_state["run_status"] = derive_run_status(current_state)
            yield node_name, update, current_state
        return
    graph = build_graph()
    current_state: ResearchState = dict(state)
    for chunk in graph.stream(state, stream_mode="updates"):
        for node_name, update in chunk.items():
            if isinstance(update, dict):
                current_state.update(update)
                current_state["run_status"] = derive_run_status(current_state)
                yield node_name, update, current_state


def resolve_mode(state: ResearchState, mode: str | None = None) -> str:
    from agent.nodes.planner_node import planner_node
    from config.settings import get_settings
    selected = mode or state.get("execution_mode") or os.getenv("AGENT_MODE", "auto")
    if selected not in {"auto", "fixed", "react", "planned"}:
        raise ValueError("AGENT_MODE must be auto, fixed, react or planned")
    if planner_node(state).get("task_type") == "daily_brief":
        return "fixed"
    if selected == "auto":
        return "planned" if get_settings().deepseek_api_key else "fixed"
    return selected

"""ReAct-style research node that selects and calls external tools."""

from agent.state import ResearchState
from tools.execution import execute_tool
from tools.registry import create_default_tool_registry


def research_node(state: ResearchState) -> dict:
    """Run selected research tools and record a compact reasoning trace."""

    registry = create_default_tool_registry()
    query = state.get("query", "")
    selected_tools = state.get("selected_tools")

    if not hasattr(registry, "get"):
        results = registry.run_all(query=query)
        return {
            "research_results": results,
            "reasoning_trace": [
                {
                    "thought": "No explicit tool plan was available, so all registered tools were used.",
                    "action": "run_all",
                    "observation": f"{len(results)} results returned.",
                }
            ],
        }

    if selected_tools is None:
        selected_tools = ["arxiv", "github"]

    if not selected_tools:
        return {
            "research_results": [],
            "reasoning_trace": [
                {
                    "thought": "The planner selected a local-RAG-only answer path.",
                    "action": "local_rag_only",
                    "observation": "External tools were skipped.",
                }
            ],
        }

    results: list[dict] = []
    trace: list[dict] = []
    for tool_name in selected_tools:
        try:
            tool = registry.get(tool_name)
        except KeyError:
            trace.append(
                {
                    "thought": f"Tool '{tool_name}' was selected but is not registered.",
                    "action": "skip",
                    "observation": "No results returned.",
                }
            )
            continue

        tool_results, tool_trace = _run_tool_with_recovery(tool, query)
        results.extend(tool_results)
        trace.append(
            {
                "thought": f"Use {tool_name} because the plan selected it for this query.",
                "action": tool_name,
                "status": tool_trace["status"],
                "attempts": tool_trace["attempts"],
                "retryable": tool_trace["retryable"],
                "latency_seconds": tool_trace["latency_seconds"],
                "error": tool_trace["error"],
                "observation": f"{len(tool_results)} results returned.",
            }
        )

    return {"research_results": results, "reasoning_trace": trace}


def _run_tool_with_recovery(tool, query: str) -> tuple[list[dict], dict]:
    """Execute a tool through the shared bounded recovery envelope."""

    envelope = execute_tool(tool, {"query": query}, max_attempts=2)
    if envelope["status"] in {"transient_error", "permanent_error", "budget_exhausted"}:
        envelope["data"] = [_degraded_result(tool.name, query, envelope["error"])]
    return envelope["data"], envelope


def _degraded_result(tool_name: str, query: str, error: str) -> dict:
    return {
        "type": "degraded_tool_result",
        "source": tool_name,
        "title": f"{tool_name} degraded result",
        "url": "",
        "query": query,
        "error": error,
        "degraded": True,
    }

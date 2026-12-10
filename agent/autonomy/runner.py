"""SQLite checkpoint lifecycle and structured run traces."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver

from agent.autonomy.graph import build_autonomous_graph


def stream_run(state: dict | None, *, run_id: str | None = None, resume: bool = False):
    if resume and not run_id:
        raise ValueError("Resuming requires a run_id")
    identity = run_id or uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", identity):
        raise ValueError("run_id must contain only letters, digits, underscores or hyphens")
    directory = Path(os.getenv("AGENT_RUNS_DIR", "data/runs"))
    directory.mkdir(parents=True, exist_ok=True)
    config = {"configurable": {"thread_id": identity}, "recursion_limit": 100}
    with SqliteSaver.from_conn_string(str(directory / "checkpoints.sqlite3")) as saver:
        graph = build_autonomous_graph(checkpointer=saver)
        snapshot = graph.get_state(config)
        if resume:
            if not snapshot.values:
                raise ValueError("Unknown run_id")
            if not snapshot.next:
                yield "finalize", dict(snapshot.values), dict(snapshot.values)
                return
            initial = None
            current = dict(snapshot.values)
        else:
            if snapshot.values:
                raise ValueError("run_id already exists; use resume or a new ID")
            initial = {**(state or {}), "run_id": identity}
            current = dict(initial)
        for chunk in graph.stream(initial, config=config, stream_mode="updates"):
            for node, update in chunk.items():
                if isinstance(update, dict):
                    current.update(update)
                    yield node, update, copy_state(current)
        if current.get("runtime", {}).get("next") == "end":
            trace = {"run_id": identity, "execution_mode": current.get("execution_mode"),
                     "query": current.get("query"), "metrics": current.get("run_metrics"),
                     "citation_validation": current.get("citation_validation"),
                     "model_requests": current.get("runtime", {}).get("request_attempts", []),
                     "events": current.get("runtime", {}).get("events", [])}
            temporary = directory / f"{identity}.json.tmp"
            temporary.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(directory / f"{identity}.json")


def copy_state(state):
    import copy
    return copy.deepcopy(state)


def invoke_run(state: dict | None, *, run_id=None, resume=False):
    final = None
    for _, _, current in stream_run(state, run_id=run_id, resume=resume):
        final = current
    if final is None:
        raise RuntimeError("No autonomous state produced")
    return final

"""Compare fixed/react/planned on identical tasks without production memory writes.

This runs real configured models. Recorded tool mode only replays external searches.
Automatic keyword metrics are proxies, never human correctness scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from agent.chat_service import ask_agent
from config.settings import get_settings
from evaluation.evaluate_end_to_end import _score_answer, _aggregate
from evaluation.isolation import isolated_evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="data/eval/local_qa_tasks_v1.jsonl")
    parser.add_argument("--modes", nargs="+", choices=["fixed", "react", "planned"], default=["fixed", "react", "planned"])
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--recorded-tools", action="store_true")
    parser.add_argument("--output", default="evaluation/agent_modes_v2.json")
    args = parser.parse_args()
    settings = get_settings()
    if not settings.deepseek_api_key:
        parser.error("A real tool-calling model is required; deterministic graph tests are in tests/test_autonomy.py")
    case_path = Path(args.cases)
    cases = [json.loads(line) for line in case_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit > 0:
        cases = cases[:args.limit]
    old_mode = os.environ.get("RESEARCH_TOOL_MODE")
    reports = {}
    try:
        if args.recorded_tools:
            os.environ["RESEARCH_TOOL_MODE"] = "recorded"
        for mode in args.modes:
            rows = []
            with isolated_evaluation():
                for case in cases:
                    started = time.perf_counter()
                    try:
                        response = ask_agent(case["query"], mode=mode)
                        state = response.state
                        # Keep public formatting and source appendices out of answer term scoring.
                        answer = state.get("report", "").split("### Sources Used", 1)[0]
                        compatible_state = normalize_trace_for_scoring(state)
                        metrics = _score_answer(case, answer, compatible_state)
                        rows.append({"id": case.get("id"), "query": case["query"], "answer": answer,
                                     **metrics, "latency_seconds": time.perf_counter() - started,
                                     "run_metrics": state.get("run_metrics", {}),
                                     "citation_validation": state.get("citation_validation", {}),
                                     "report_error": state.get("report_error", ""),
                                     "trace": state.get("reasoning_trace", []), "review": state.get("review", {})})
                    except Exception as exc:
                        rows.append({"id": case.get("id"), "task_completion": 0.0,
                                     "latency_seconds": time.perf_counter() - started, "error": type(exc).__name__})
            reports[mode] = {"aggregate": _aggregate(rows), "cases": rows}
    finally:
        if old_mode is None:
            os.environ.pop("RESEARCH_TOOL_MODE", None)
        else:
            os.environ["RESEARCH_TOOL_MODE"] = old_mode
    payload = {"metric_version": "2.1", "cases_sha256": hashlib.sha256(case_path.read_bytes()).hexdigest(),
               "report_protocol": os.getenv("REPORT_PROTOCOL", "evidence_v1"),
               "model": settings.llm_model, "embedding": settings.embedding_model,
               "tool_mode": "recorded" if args.recorded_tools else old_mode or "live",
               "retrieval": {"fusion": os.getenv("AGENT_RETRIEVAL_FUSION", "rrf"),
                             "reranker": os.getenv("AGENT_RERANKER", "lexical")},
               "notes": ["Model and retrieval configurations differ between fixed baseline and autonomous modes.",
                         "Not a semantic correctness benchmark; human labels are required.",
                         "Both report paths record HTTP attempts; unknown token usage remains null.",
                         "Citation validation measures bindings and quotes, not semantic correctness."],
               "modes": reports}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {output}")


def normalize_trace_for_scoring(state):
    aliases = {"search_arxiv": "arxiv", "search_github": "github", "search_local_knowledge": "local_rag_only", "read_source_context": "local_rag_only"}
    return {**state,
            "selected_tools": [aliases.get(t, t) for t in state.get("selected_tools", []) if aliases.get(t, t) != "local_rag_only"],
            "reasoning_trace": [{**t, "action": aliases.get(t.get("action"), t.get("action"))} for t in state.get("reasoning_trace", [])]}


if __name__ == "__main__":
    main()

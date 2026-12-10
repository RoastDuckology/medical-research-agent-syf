"""Offline synthetic contract probes plus a real LangGraph repair demonstration."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

from evidence.report import validate_report
from evidence.schema import source_id
from evaluation.isolation import isolated_evaluation


DEFAULT_CASES = Path(__file__).resolve().parents[1] / "data/eval/evidence_protocol_cases_v1.json"


def evaluate_cases(path: Path) -> dict:
    raw = path.read_bytes()
    fixture = json.loads(raw)
    evidence = {key: {"evidence_id": key, "source_id": item["source_id"],
                      "visible_text": item["text"], "visible_sha256": hashlib.sha256(item["text"].encode()).hexdigest()}
                for key, item in fixture["evidence"].items()}
    rows = []
    for case in fixture["cases"]:
        snapshot = copy.deepcopy(evidence)
        if case.get("mutate_snapshot"):
            snapshot["E-demo"]["visible_text"] += " Unversioned update."
        _, result = validate_report(json.dumps(case["draft"]), snapshot)
        rows.append({"id": case["id"], "expected_structural_pass": case["expected_structural_pass"],
                     "matches_expectation": result["passed"] == case["expected_structural_pass"],
                     "requires_semantic_rejection": case.get("requires_semantic_rejection", False), **result})
    return {"suite": "evidence-protocol-v1", "data_origin": "synthetic", "model_mode": "none",
            "cases_sha256": hashlib.sha256(raw).hexdigest(), "case_count": len(rows),
            "matched_expectations": sum(row["matches_expectation"] for row in rows),
            "semantic_accuracy": None,
            "limitation": "Structural probes only; semantic_counterexample intentionally passes binding checks.",
            "cases": rows}


def run_scripted_graph() -> dict:
    from agent.autonomy.graph import build_autonomous_graph
    from agent.autonomy.tools import ResearchTools
    document = {"source": "synthetic_experiment.md", "filename": "synthetic_experiment.md", "chunk_index": 0,
                "content": "The synthetic baseline uses stereo input. No clinical performance has been measured.",
                "document_type": "daily_log", "memory_score": 0.9}
    reference = source_id(document)
    document["source_id"] = reference
    valid = {"claims": [{"text": "模拟基线使用双目输入。", "kind": "fact", "citations": [
        {"evidence_id": "E-" + reference, "quote": "The synthetic baseline uses stereo input."}]}],
        "limitations": ["全部资料是合成数据，没有临床性能验证。"], "next_steps": ["补充受控对照实验。"]}
    invalid = copy.deepcopy(valid)
    invalid["claims"][0]["citations"][0]["evidence_id"] = "E-fabricated"
    responses = [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "demo-call", "type": "function",
         "function": {"name": "search_local_knowledge", "arguments": '{"query":"synthetic baseline"}'}}]},
        {"role": "assistant", "content": "Evidence collected."},
        {"role": "assistant", "content": json.dumps(invalid, ensure_ascii=False)},
        {"role": "assistant", "content": json.dumps(valid, ensure_ascii=False)},
        {"role": "assistant", "content": json.dumps({"action": "accept", "issues": [], "missing_evidence": [], "task_statuses": []})},
    ]
    class ScriptedModel:
        def complete(self, messages, tools=None, *, json_mode=False, before_request):
            before_request()
            return responses.pop(0)
    class SyntheticTools(ResearchTools):
        def execute(self, name, arguments, documents, deadline):
            return {"status": "success", "data": [document], "attempts": 1, "retryable": False,
                    "error": "", "has_more": False, "latency_seconds": 0.0}
    old_protocol = os.environ.get("REPORT_PROTOCOL")
    try:
        os.environ["REPORT_PROTOCOL"] = "evidence_v1"
        with isolated_evaluation():
            state = build_autonomous_graph(model=ScriptedModel(), tools=SyntheticTools()).invoke(
                {"query": "总结模拟双目实验，并说明证据限制。", "execution_mode": "react"})
    finally:
        if old_protocol is None:
            os.environ.pop("REPORT_PROTOCOL", None)
        else:
            os.environ["REPORT_PROTOCOL"] = old_protocol
    return {"data_origin": "synthetic", "model_mode": "scripted_not_real_llm",
            "report": state["report"], "metrics": state["run_metrics"],
            "validation": state["citation_validation"], "events": state["runtime"]["events"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output-dir", type=Path, default=Path("data/runs/evidence-demo"))
    args = parser.parse_args()
    results = evaluate_cases(args.cases)
    demo = run_scripted_graph()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, value in (("structural_results.json", results), ("scripted_graph.json", demo)):
        (args.output_dir / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "demo_report.md").write_text(
        "# Synthetic Evidence Protocol Demo\n\nScripted model; real LangGraph execution; no external API.\n\n"
        + demo["report"], encoding="utf-8")
    print(f"Structural probes: {results['matched_expectations']}/{results['case_count']} matched expectations.")
    print(f"Scripted graph: revisions={demo['metrics']['revisions']}; binding_checks={demo['validation']['passed']}.")
    print("Not a real-model quality benchmark. Semantic accuracy: N/A.")
    print(f"Artifacts: {args.output_dir}")
    if results["matched_expectations"] != results["case_count"] or not demo["validation"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

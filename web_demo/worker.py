"""Run the existing workflow, emitting only an allowlisted public result."""

import contextlib
import json
import re
import sys
import time
import uuid
from pathlib import Path

from evidence.report import render_report, validate_report
from web_demo.corpus import documents
from web_demo.live import PREFIX


def project_result(state: dict, elapsed_ms: float) -> dict:
    """Never export runtime messages, private reasoning, credentials or raw errors."""
    evidence = state.get("evidence_records", {})
    draft, validation = validate_report(json.dumps(state.get("report_draft", {})), evidence)
    if state.get("report_error") or draft is None or not validation["passed"]:
        return {"type": "error", "message": "模型报告未通过生成或引用校验，未将 Mock 或无效草稿显示为真实报告。"}
    records = []
    for identifier, record in evidence.items():
        quote = next((c.quote for claim in draft.claims for c in claim.citations if c.evidence_id == identifier), "")
        filename = re.split(r"[/\\]", record.get("filename", ""))[-1]
        records.append({"id": identifier, "title": record.get("title") or filename or identifier,
                        "kind": record.get("source_type", "evidence"), "date": "",
                        "filename": filename, "content": record["visible_text"], "quote": quote,
                        "metrics": [], "metric_label": "", "tags": ""})
    metrics = state.get("run_metrics", {})
    reflection = state.get("reflection", {})
    public_evidence = {key: {**record, "filename": re.split(r"[/\\]", record.get("filename", ""))[-1]}
                       for key, record in evidence.items()}
    return {"type": "result", "mode": "live", "run_id": state.get("run_id") or uuid.uuid4().hex[:12],
            "query": state["query"], "report": draft.model_dump(), "documents": records,
            "validation": validation, "markdown": render_report(draft, public_evidence),
            "elapsed_ms": elapsed_ms, "model_calls": metrics.get("llm_calls"),
            "total_tokens": metrics.get("llm_usage", {}).get("total_tokens"),
            "semantic_review": reflection.get("semantic_verification", "not_evaluated"),
            "review_passed": bool(reflection.get("passed"))}


def main():
    request = json.loads(sys.stdin.readline())
    channel = sys.stdout

    def emit(payload):
        channel.write(PREFIX + json.dumps(payload, ensure_ascii=False) + "\n")
        channel.flush()

    started = time.perf_counter()
    try:
        # Libraries may print progress; only prefixed public events reach the browser.
        with contextlib.redirect_stdout(sys.stderr):
            from config.settings import get_settings
            if not get_settings().deepseek_api_key:
                raise ValueError("Missing credentials")
            folder = Path("logs")
            folder.mkdir(exist_ok=True)
            for doc in documents():
                (folder / doc["filename"]).write_text(
                    f"# {doc['title']}\n\n日期：{doc['date']}\n\n{doc['content']}\n", encoding="utf-8")
            emit({"type": "step", "node": "index", "label": "建立隔离的合成资料向量索引", "status": "running"})
            from agent.chat_service import ensure_knowledge_base
            from agent.workflow import stream_updates
            ensure_knowledge_base()
            emit({"type": "step", "node": "index", "label": "隔离索引已就绪", "status": "done"})
            state = None
            for node, _, current in stream_updates({"query": request["query"]}, mode=request["strategy"]):
                state = current
                emit({"type": "step", "node": node, "label": f"LangGraph / {node}", "status": "done"})
            if state is None:
                raise RuntimeError("No result")
            emit(project_result(state, round((time.perf_counter() - started) * 1000, 1)))
    except Exception:
        emit({"type": "error", "message": "真实 Agent 执行失败。请运行 app.py --check-api 检查服务配置；首次 embedding 下载也需要网络。"})


if __name__ == "__main__":
    main()

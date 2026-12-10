"""Local research API: synthetic demo or isolated live workflow with explicit consent."""

import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from starlette.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from evidence.report import render_report, validate_report
from web_demo.corpus import documents, search

app = FastAPI(title="Research Evidence Workbench", docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])


class ResearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=2, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=6)
    mode: Literal["synthetic_demo", "live"] = "synthetic_demo"
    strategy: Literal["fixed", "react", "planned"] = "planned"
    consent: bool = False


def event(kind: str, **payload) -> str:
    return json.dumps({"type": kind, **payload}, ensure_ascii=False) + "\n"


def execute(request: ResearchRequest):
    """Emit bounded public events and reuse the production evidence validator."""
    started = time.perf_counter()
    run_id = uuid.uuid4().hex[:12]
    yield event("step", node="retrieve", label="检索合成知识库", status="running")
    matches = search(request.query, request.top_k)
    yield event("step", node="retrieve", label=f"SQLite FTS5 · {len(matches)} 条匹配", status="done")
    yield event("sources", documents=matches)
    yield event("step", node="compose", label="组装预编写的证据结论", status="running")
    evidence = {d["id"]: {"evidence_id": d["id"], "visible_text": d["content"],
                "visible_sha256": hashlib.sha256(d["content"].encode()).hexdigest(),
                "filename": d["filename"], "source_type": "synthetic_demo", "title": d["title"]}
                for d in matches}
    report = {"claims": [{"kind": "fact", "text": d["claim"], "citations": [
                {"evidence_id": d["id"], "quote": d["quote"]}]} for d in matches],
              "limitations": ["全部资料、实验数字与结论均为人工构造的演示内容；没有调用 LLM 或外部搜索。",
                              "引用校验只检查绑定与摘录一致性，不证明科研结论正确。"],
              "next_steps": ["用真实且允许外发的资料进行独立验证，并对结论做人工审核。"]}
    if not matches:
        report["limitations"].insert(0, "合成知识库未找到相关证据，不能回答这个问题。")
    yield event("step", node="compose", label="演示结论已组装 · 非模型生成", status="done")
    draft, validation = validate_report(json.dumps(report, ensure_ascii=False), evidence)
    yield event("step", node="validate", label="复用 evidence_v1 结构校验", status="done" if validation["passed"] else "error")
    if draft is None or not validation["passed"]:
        yield event("error", message="演示资料的引用校验失败，报告未展示。")
        return
    yield event("result", run_id=run_id, query=request.query, report=report, documents=matches,
                validation=validation, markdown=render_report(draft, evidence),
                elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
                model_calls=0, mode="synthetic_demo")


@app.get("/api/corpus")
def corpus():
    return {"mode": "synthetic_demo", "documents": documents()}


@app.post("/api/research")
async def research(request: ResearchRequest, http: Request):
    if request.mode == "live":
        from web_demo.live import LIVE_LOCK, live_ready, stream_live
        origin = http.headers.get("origin")
        try:
            same_origin = not origin or urlsplit(origin).netloc == http.headers.get("host")
        except ValueError:
            same_origin = False
        if (http.headers.get("x-research-client") != "workbench"
                or not same_origin):
            raise HTTPException(403, "Same-origin workbench access required")
        if not request.consent:
            raise HTTPException(400, "Explicit paid API consent required")
        if not live_ready():
            raise HTTPException(503, "Configure the project .env before live research")
        if LIVE_LOCK.locked():
            raise HTTPException(429, "One live research task is already running")
        await LIVE_LOCK.acquire()
        return StreamingResponse(stream_live(request), media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
    return StreamingResponse(execute(request), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.get("/api/capabilities")
def capabilities():
    from web_demo.live import live_ready
    return {"live_configured": live_ready(), "corpus": "synthetic_only", "max_live_concurrency": 1}


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="workbench")

"""Real local HTTP + subprocess + RAG + workflow; upstream LLM is scripted."""

import hashlib
import json
import re
import threading
import asyncio
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from web_demo.server import app
from web_demo.worker import project_result
from web_demo.live import worker_environment
from web_demo.server import ResearchRequest

client = TestClient(app)


def test_secret_free_capabilities():
    response = client.get("/api/capabilities")
    assert response.json()["live_configured"] is False
    assert "key" not in response.text.lower()


@pytest.mark.parametrize("headers,consent,status", [({}, True, 403),
    ({"X-Research-Client":"workbench", "Origin":"https://untrusted.example"},True,403),
    ({"X-Research-Client":"workbench"},False,400),
    ({"X-Research-Client":"workbench"},True,503)])
def test_live_access_guards(headers, consent, status):
    response = client.post("/api/research", headers=headers,
                           json={"query":"test", "mode":"live", "consent":consent})
    assert response.status_code == status


def test_isolated_environment(tmp_path):
    env = worker_environment(str(tmp_path), 2)
    assert env["EXTRA_MARKDOWN_FILES"] == ""
    assert env["MEMORY_READ_ENABLED"] == "0"
    assert env["RETRIEVAL_TOP_K"] == "2"
    assert env["VECTOR_DB_PATH"].startswith(str(tmp_path))


def test_projection_drops_private_fields():
    text = "Synthetic input only."
    record = {"visible_text":text, "visible_sha256":hashlib.sha256(text.encode()).hexdigest(),
              "filename":"/private/path/demo.md", "source_type":"synthetic"}
    state = {"query":"test", "runtime":{"messages":["secret scratchpad"]}, "report_error":"",
             "evidence_records":{"E1":record}, "report_draft":{"claims":[
                 {"kind":"fact", "text":"Synthetic input", "citations":[{"evidence_id":"E1", "quote":text}]}],
                 "limitations":["Synthetic"], "next_steps":[]}}
    result = project_result(state, 1)
    assert result["type"] == "result"
    assert "runtime" not in result
    assert result["documents"][0]["filename"] == "demo.md"
    assert "/private/path" not in result["markdown"]
    state["report_error"] = "secret upstream response"
    failed = project_result(state, 1)
    assert failed["type"] == "error"
    assert "secret" not in json.dumps(failed)


@pytest.mark.parametrize("timeout", [False, True])
def test_worker_is_killed_and_lock_released(monkeypatch, timeout):
    from web_demo import live
    real_popen = subprocess.Popen
    workers = []

    def sleeping_worker(args, **kwargs):
        script = "import time; time.sleep(60)" if timeout else (
            "import time; print('@@RESEARCH_EVENT@@{\"type\":\"step\"}',flush=True); time.sleep(60)")
        process = real_popen([sys.executable, "-c", script], **kwargs)
        workers.append(process)
        return process

    monkeypatch.setattr(live.subprocess, "Popen", sleeping_worker)
    if timeout:
        monkeypatch.setattr(live, "WORKER_TIMEOUT", 0.1)

    async def check():
        await live.LIVE_LOCK.acquire()
        stream = live.stream_live(ResearchRequest(query="test"))
        if timeout:
            events = [line async for line in stream]
            assert json.loads(events[-1])["type"] == "error"
        else:
            await stream.__anext__()
            await stream.aclose()
        assert workers[0].poll() is not None
        assert not live.LIVE_LOCK.locked()

    asyncio.run(check())


def test_full_live_transport_with_scripted_provider(monkeypatch):
    calls = []

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(payload)
            prompt = "\n".join(str(m.get("content", "")) for m in payload["messages"])
            match = re.search(r"evidence_id: (E-[a-f0-9]+)", prompt)
            assert match, "Workflow must supply retrieved evidence"
            # Quote a real visible metadata token: this tests binding, not answer quality.
            quote = match.group(0)
            report = {"claims":[{"kind":"fact", "text":"脚本化供应商验证证据绑定。",
                        "citations":[{"evidence_id":match.group(1), "quote":quote}]}],
                      "limitations":["合成 HTTP 响应，不代表模型质量。"], "next_steps":[]}
            body = json.dumps({"id":"scripted-transport", "model":"scripted",
                "choices":[{"finish_reason":"stop", "message":{"role":"assistant", "content":json.dumps(report)}}],
                "usage":{"prompt_tokens":100, "completion_tokens":50, "total_tokens":150}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-test-only")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("LLM_MODEL", "scripted")
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "")
    monkeypatch.setenv("LLM_FAILURE_COOLDOWN_SECONDS", "0")
    monkeypatch.setenv("CONTEXT_BUDGET_TOKENS", "12000")
    monkeypatch.setenv("RETRIEVAL_DOMAIN_GUARD", "0")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    try:
        response = client.post("/api/research", headers={"X-Research-Client":"workbench"},
            json={"query":"总结本地 StereoVLA 实验记录", "mode":"live", "strategy":"fixed", "consent":True})
        assert response.status_code == 200
        events = [json.loads(line) for line in response.text.splitlines()]
        result = events[-1]
        assert result["type"] == "result", events
        assert result["mode"] == "live"
        assert result["validation"]["passed"]
        assert result["model_calls"] == 1
        assert result["total_tokens"] == 150
        assert calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

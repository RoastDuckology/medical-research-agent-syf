"""Bounded subprocess bridge: isolate each web run from personal Agent storage."""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "@@RESEARCH_EVENT@@"
LIVE_LOCK = asyncio.Lock()
WORKER_TIMEOUT = 300


def live_ready() -> bool:
    from config.settings import get_settings
    try:
        return bool(get_settings().deepseek_api_key)
    except (ValueError, TypeError):
        return False


def worker_environment(directory: str, top_k: int) -> dict[str, str]:
    """Override every corpus and memory location before the child imports Agent code."""
    env = dict(os.environ)
    env.update(PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
               LOGS_DIR=str(Path(directory) / "logs"), EXTRA_MARKDOWN_FILES="",
               PAPER_NOTES_DIR=str(Path(directory) / "notes"), PAPERS_DIR=str(Path(directory) / "papers"),
               PAPER_TEXT_DIR=str(Path(directory) / "paper_text"), ENABLE_PDF_INGESTION="0",
               VECTOR_DB_PATH=str(Path(directory) / "vectors"),
               MEMORY_DB_PATH=str(Path(directory) / "memory.sqlite3"),
               AGENT_RUNS_DIR=str(Path(directory) / "runs"),
               MEMORY_READ_ENABLED="0", MEMORY_WRITE_ENABLED="0", REPORT_PROTOCOL="evidence_v1",
               RETRIEVAL_TOP_K=str(top_k), AGENT_MAX_SECONDS="180", AGENT_MAX_LLM_CALLS="12",
               AGENT_MAX_TOOL_CALLS="6", AGENT_MAX_REPLANS="1", AGENT_MAX_REVISIONS="1")
    return env


async def stream_live(request):
    """Kill the worker on timeout/disconnect, then remove its isolated artifacts."""
    process = None
    try:
        with tempfile.TemporaryDirectory(prefix="research-web-", ignore_cleanup_errors=True) as directory:
            process = subprocess.Popen(
                [sys.executable, "-m", "web_demo.worker"], cwd=directory,
                env=worker_environment(directory, request.top_k), stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            process.stdin.write(json.dumps({"query": request.query, "strategy": request.strategy}) + "\n")
            process.stdin.close()
            deadline = asyncio.get_running_loop().time() + WORKER_TIMEOUT
            completed = False
            try:
                while True:
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0:
                        raise asyncio.TimeoutError
                    line = await asyncio.wait_for(asyncio.to_thread(process.stdout.readline), remaining)
                    if not line:
                        break
                    if line.startswith(PREFIX):
                        payload = json.loads(line[len(PREFIX):])
                        completed |= payload.get("type") in {"result", "error"}
                        yield json.dumps(payload, ensure_ascii=False) + "\n"
                if not completed:
                    yield json.dumps({"type": "error", "message": "Agent 进程未返回完整报告，请检查依赖、模型配置和网络。"}, ensure_ascii=False) + "\n"
            finally:
                if process.poll() is None:
                    process.kill()
                await asyncio.to_thread(process.wait)
                process.stdout.close()
    except asyncio.TimeoutError:
        yield json.dumps({"type": "error", "message": "运行超过 300 秒，已终止任务。"}, ensure_ascii=False) + "\n"
    except (OSError, ValueError):
        yield json.dumps({"type": "error", "message": "无法启动或读取 Agent 进程。"}, ensure_ascii=False) + "\n"
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            await asyncio.to_thread(process.wait)
        LIVE_LOCK.release()

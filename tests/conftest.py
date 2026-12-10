"""Pytest configuration for local package imports."""

import sys
import pytest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(autouse=True)
def isolate_test_runtime(monkeypatch, tmp_path):
    from llm import health
    monkeypatch.setenv("AGENT_MODE", "fixed")
    monkeypatch.setenv("REPORT_PROTOCOL", "legacy")
    monkeypatch.setenv("EMBEDDING_MODEL", "hash")
    if sys.platform == "win32":
        monkeypatch.setenv("CHROMA_API_IMPL", "chromadb.api.segment.SegmentAPI")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("MEMORY_DB_PATH", str(tmp_path / "memory.sqlite3"))
    monkeypatch.setenv("AGENT_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("RESEARCH_TOOL_MODE", "live")
    monkeypatch.setattr(health, "HEALTH_PATH", tmp_path / "health.json")

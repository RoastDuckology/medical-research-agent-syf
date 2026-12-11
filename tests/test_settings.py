"""Configuration path and validation tests."""

import pytest

from config import settings as settings_module


def test_relative_data_paths_are_project_rooted(monkeypatch):
    monkeypatch.setenv("VECTOR_DB_PATH", "data/test-vector-db")
    monkeypatch.setenv("LOGS_DIR", "data/test-logs")

    loaded = settings_module.get_settings()

    assert loaded.vector_db_path == settings_module.PROJECT_ROOT / "data/test-vector-db"
    assert loaded.logs_dir == settings_module.PROJECT_ROOT / "data/test-logs"


def test_invalid_chunk_overlap_is_rejected(monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE", "100")
    monkeypatch.setenv("CHUNK_OVERLAP", "100")

    with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
        settings_module.get_settings()

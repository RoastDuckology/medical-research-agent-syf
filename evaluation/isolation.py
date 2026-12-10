"""Evaluation scope: no production interaction memory, checkpoints or health state."""

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def isolated_evaluation():
    from llm import health
    with TemporaryDirectory(prefix="research-eval-") as directory:
        root = Path(directory)
        updates = {"MEMORY_DB_PATH": str(root / "memory.sqlite3"),
                   "MEMORY_WRITE_ENABLED": "0", "MEMORY_READ_ENABLED": "0",
                   "AGENT_RUNS_DIR": str(root / "runs"), "LLM_FAILURE_COOLDOWN_SECONDS": "0"}
        old = {key: os.environ.get(key) for key in updates}
        old_health = health.HEALTH_PATH
        try:
            os.environ.update(updates)
            health.HEALTH_PATH = root / "health.json"
            yield
        finally:
            health.HEALTH_PATH = old_health
            for key, value in old.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

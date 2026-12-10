"""Per-request SQLite FTS5 corpus, seeded only from versioned synthetic JSON."""

import json
import re
import sqlite3
from pathlib import Path

FIXTURE = Path(__file__).parent / "fixtures" / "corpus.json"
ALIASES = {"双目": "stereo", "立体": "stereo", "遮挡": "occlusion", "医疗": "medical",
           "多模态": "multimodal", "世界模型": "world model", "规划": "planning", "预测": "prediction"}
STOPWORDS = {"the", "a", "an", "and", "of", "what", "is", "compare", "summarize", "in", "for"}


def documents() -> list[dict]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def search(query: str, limit: int = 4) -> list[dict]:
    """Rank matched demo documents; never force a match for unsupported queries."""
    rows = documents()
    expanded = query.lower()
    for word, alias in ALIASES.items():
        if word in expanded:
            expanded += " " + alias
    tokens = [t for t in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", expanded) if t not in STOPWORDS]
    if not tokens:
        return []
    # Tokens cannot contain FTS operators or quotes. SQL values remain bound parameters.
    expression = " OR ".join(f'"{t}"' for t in dict.fromkeys(tokens[:40]))
    connection = sqlite3.connect(":memory:")
    try:
        connection.execute("CREATE VIRTUAL TABLE corpus USING fts5(id UNINDEXED, title, tags, content)")
        connection.executemany("INSERT INTO corpus VALUES (?, ?, ?, ?)",
                               [(d["id"], d["title"], d["tags"], d["content"]) for d in rows])
        matches = connection.execute(
            "SELECT id FROM corpus WHERE corpus MATCH ? ORDER BY bm25(corpus) LIMIT ?",
            (expression, limit)).fetchall()
        by_id = {d["id"]: d for d in rows}
        return [by_id[row[0]] for row in matches]
    finally:
        connection.close()

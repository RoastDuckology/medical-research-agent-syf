"""Synthetic workbench contract tests; no API calls or private corpus access."""

import json

import pytest
from fastapi.testclient import TestClient

from web_demo.corpus import documents, search
from web_demo.server import app

client = TestClient(app)


def test_static_and_corpus():
    assert client.get("/").status_code == 200
    assert client.get("/vendor/lucide.min.js").status_code == 200
    rows = client.get("/api/corpus").json()["documents"]
    assert len(rows) == 6
    assert all("合成" in d["content"] for d in rows)


@pytest.mark.parametrize("query,expected", [("StereoVLA 双目", {"S01", "S02"}),
                                             ("医疗视觉", {"S03", "S04"}),
                                             ("世界模型", {"S05", "S06"})])
def test_retrieval_topics(query, expected):
    assert {d["id"] for d in search(query)} == expected


def test_injection_and_unknown_question():
    assert search('" OR 1=1; DROP TABLE corpus; --') == []
    assert search("unrelatedastronomyquestion") == []
    assert len(documents()) == 6


def test_stream_and_evidence_bindings():
    response = client.post("/api/research", json={"query": "StereoVLA", "top_k": 2})
    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines()]
    result = events[-1]
    assert result["type"] == "result"
    assert result["validation"]["passed"]
    assert result["validation"]["semantic_status"] == "not_evaluated"
    assert result["model_calls"] == 0
    assert len(result["report"]["claims"]) == 2
    by_id = {d["id"]: d for d in result["documents"]}
    for claim in result["report"]["claims"]:
        for citation in claim["citations"]:
            assert citation["quote"] in by_id[citation["evidence_id"]]["content"]


def test_empty_evidence_refuses():
    response = client.post("/api/research", json={"query": "unrelatedastronomyquestion"})
    result = json.loads(response.text.splitlines()[-1])
    assert result["report"]["claims"] == []
    assert "不能回答" in result["report"]["limitations"][0]


@pytest.mark.parametrize("body", [{"query":"x"}, {"query":"x"*1001},
                                  {"query":"stereo", "top_k":100},
                                  {"query":"stereo", "private_path":".env"}])
def test_request_bounds(body):
    assert client.post("/api/research", json=body).status_code == 422


def test_no_private_files_served():
    assert client.get("/.env").status_code == 404
    assert client.get("/data/logs").status_code == 404

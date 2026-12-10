"""Allowlisted, schema-validated research tools with source-scoped context reads."""

from __future__ import annotations

import os
import time

from agent.autonomy.schemas import LocalSearchArgs, ReadContextArgs, SearchArgs
from tools.execution import execute_tool
from tools.registry import create_default_tool_registry
from evidence.schema import source_id


ARGUMENT_MODELS = {
    "search_local_knowledge": LocalSearchArgs,
    "read_source_context": ReadContextArgs,
    "search_arxiv": SearchArgs,
    "search_github": SearchArgs,
}
DESCRIPTIONS = {
    "search_local_knowledge": "Search local research logs or paper PDF chunks. Use exact arXiv paper_id when known. Returns source_id for context reading.",
    "read_source_context": "Read adjacent chunks for a source_id returned by local search in this run. No arbitrary file access.",
    "search_arxiv": "Search external paper metadata. Use a concise topical query, not the whole user instruction.",
    "search_github": "Search external code repositories. Use a concise repository/topic query.",
}


def tool_schemas() -> list[dict]:
    return [{"type": "function", "function": {"name": name, "description": DESCRIPTIONS[name],
            "parameters": model.model_json_schema()}} for name, model in ARGUMENT_MODELS.items()]


class ResearchTools:
    def validate(self, name: str, arguments: dict) -> dict:
        if name not in ARGUMENT_MODELS:
            raise ValueError(f"Unknown tool: {name}")
        parsed = ARGUMENT_MODELS[name].model_validate(arguments).model_dump()
        if "query" in parsed:
            parsed["query"] = " ".join(parsed["query"].split())
            if not parsed["query"]:
                raise ValueError("Query cannot be blank")
        return parsed

    def execute(self, name: str, arguments: dict, documents: list[dict], deadline: float) -> dict:
        if name in {"search_arxiv", "search_github"}:
            tool = create_default_tool_registry().get(name.removeprefix("search_"))
            return execute_tool(tool, {**arguments, "timeout": max(0.1, deadline - time.time())}, deadline=deadline)
        started = time.monotonic()
        try:
            if name == "search_local_knowledge":
                data = self._search(**arguments)
            else:
                match = next((d for d in documents if d.get("source_id") == arguments["source_id"]), None)
                if match is None:
                    raise ValueError("source_id was not returned by local search in this run")
                data = self._context(match)
            return {"status": "success" if data else "empty", "data": data, "error": "",
                    "attempts": 1, "retryable": False, "has_more": False,
                    "latency_seconds": time.monotonic() - started}
        except Exception as exc:
            return {"status": "permanent_error", "data": [], "error": f"{name} failed ({type(exc).__name__}): {str(exc)[:180]}",
                    "attempts": 1, "retryable": False, "has_more": False,
                    "latency_seconds": time.monotonic() - started}

    def _search(self, query: str, source_type: str, paper_id: str) -> list[dict]:
        from rag.retriever import retrieve_documents
        backend = os.getenv("AGENT_RERANKER", "lexical")
        documents = retrieve_documents(
            query, top_k=5, candidate_k=20, domain_guard=False, min_score=0.0,
            expand=False, document_types=None if source_type == "all" else [source_type],
            paper_id=paper_id, fusion=os.getenv("AGENT_RETRIEVAL_FUSION", "rrf"),
            rerank=backend != "none", reranker_backend=backend,
            recency=source_type in {"experiment_progress_log", "daily_log"},
        )
        return [{**d, "source_id": source_id(d)} for d in documents]

    def _context(self, hit: dict) -> list[dict]:
        from rag.vector_store import create_or_load_vector_store
        raw = create_or_load_vector_store().get(where={"source": hit["source"]}, include=["documents", "metadatas"])
        matches = []
        for content, meta in zip(raw.get("documents") or [], raw.get("metadatas") or []):
            meta = meta or {}
            same_page = meta.get("page_start", "") == hit.get("page_start", "")
            same_section = meta.get("heading_path", "") == hit.get("heading_path", "")
            nearby = abs(int(meta.get("chunk_index", 0)) - int(hit.get("chunk_index", 0))) <= 1
            if same_page and same_section and nearby:
                item = {**meta, "content": content, "memory_score": hit.get("memory_score", 0.5)}
                matches.append({**item, "source_id": source_id(item)})
        return sorted(matches, key=lambda d: int(d.get("chunk_index", 0)))[:3]

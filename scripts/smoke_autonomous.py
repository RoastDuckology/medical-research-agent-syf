"""Real-model smoke test with synthetic evidence and an isolated vector store."""

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import get_settings
from evaluation.isolation import isolated_evaluation


def main():
    if not get_settings().deepseek_api_key:
        raise SystemExit("Configure DEEPSEEK_API_KEY before running this online smoke test.")
    keys = ("VECTOR_DB_PATH", "EMBEDDING_MODEL", "CHROMA_API_IMPL", "LLM_MAX_TOKENS", "LLM_RETRY_ATTEMPTS")
    previous = {key: os.environ.get(key) for key in keys}
    try:
        with tempfile.TemporaryDirectory() as tmp, isolated_evaluation():
            os.environ.update(VECTOR_DB_PATH=str(Path(tmp) / "vectors"), EMBEDDING_MODEL="hash",
                              LLM_MAX_TOKENS="1400", LLM_RETRY_ATTEMPTS="1")
            if sys.platform == "win32":
                os.environ["CHROMA_API_IMPL"] = "chromadb.api.segment.SegmentAPI"
            from langchain_core.documents import Document
            from rag.embedding import clear_embedding_model_cache
            from rag.vector_store import create_or_load_vector_store, index_documents, _cached_vector_store
            from agent.autonomy.graph import build_autonomous_graph
            from agent.autonomy.schemas import Limits
            store = create_or_load_vector_store()
            try:
                index_documents([Document(
                    page_content="Synthetic experiment note: StereoVLA baseline training has not yet been validated. "
                                 "The next step is a reproducible baseline run. No accuracy results are available.",
                    metadata={"source": "synthetic_note.md", "filename": "synthetic_note.md",
                              "chunk_index": 0, "source_type": "paper_note"})])
                graph = build_autonomous_graph(limits=Limits(tool_calls=3, llm_calls=10, seconds=150))
                result = graph.invoke({"query": "Using only local notes, describe the validation status of the "
                                                "StereoVLA baseline. Do not search external sources.",
                                       "execution_mode": "planned"})
                summary = {"metrics": result.get("run_metrics"), "review": result.get("review", {}).get("action"),
                           "documents": len(result.get("retrieved_documents", [])), "error": result.get("report_error")}
                print(json.dumps(summary, ensure_ascii=True))
                if summary["review"] != "accept" or not summary["documents"] or summary["error"]:
                    raise SystemExit(1)
            finally:
                # Release Windows HNSW file handles before TemporaryDirectory cleanup.
                store._client._system.stop()
                _cached_vector_store.cache_clear()
                clear_embedding_model_cache()
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


if __name__ == "__main__":
    main()

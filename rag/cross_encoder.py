"""Optional real cross-encoder; model errors remain visible to the tool caller."""

import os
from functools import lru_cache


@lru_cache(maxsize=1)
def _model(model_name: str):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name, device="cpu", max_length=512)


def cross_encoder_rerank(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    if not candidates:
        return []
    model = _model(os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base"))
    pairs = [(query, item["document"].page_content) for item in candidates]
    scores = model.predict(pairs, show_progress_bar=False, batch_size=8)
    rescored = [{**item, "rerank_score": float(score)} for item, score in zip(candidates, scores)]
    # Preserve fusion/memory scores: reranker logits have a different scale.
    return sorted(rescored, key=lambda item: item["rerank_score"], reverse=True)[:top_k]

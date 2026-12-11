"""Chroma vector store helpers for the local RAG index."""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config.settings import get_settings
from rag.embedding import clear_embedding_model_cache, get_embedding_model


logger = logging.getLogger(__name__)


def create_or_load_vector_store() -> Chroma:
    """Create or load the persistent Chroma vector store."""

    settings = get_settings()
    settings.vector_db_path.mkdir(parents=True, exist_ok=True)
    return _cached_vector_store(
        settings.chroma_collection_name,
        str(settings.vector_db_path),
        os.getenv("CHROMA_API_IMPL", "").strip(),
    )


@lru_cache(maxsize=4)
def _cached_vector_store(collection_name: str, persist_directory: str, api_impl: str = "") -> Chroma:
    """Return a cached Chroma client for Streamlit reruns and repeated queries."""

    options = {}
    if api_impl:
        from chromadb.config import Settings
        options["client_settings"] = Settings(chroma_api_impl=api_impl, anonymized_telemetry=False)
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embedding_model(),
        persist_directory=persist_directory,
        **options,
    )


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _document_id(document: Document) -> str:
    source = str(document.metadata.get("source", ""))
    chunk_index = str(document.metadata.get("chunk_index", ""))
    page_start = str(document.metadata.get("page_start", ""))
    page_end = str(document.metadata.get("page_end", ""))
    content_digest = _content_hash(document.page_content)
    raw_id = f"{source}|{page_start}|{page_end}|{chunk_index}|{content_digest}"
    return hashlib.sha256(raw_id.encode("utf-8")).hexdigest()


def index_documents(documents: list[Document]) -> dict[str, Any]:
    """Synchronize document chunks into Chroma by stable source slots."""

    vector_store = create_or_load_vector_store()
    added = 0
    skipped = 0
    updated = 0
    removed = 0

    existing = vector_store.get(include=["metadatas"])
    existing_ids = list(existing.get("ids", []))
    existing_metadatas = list(existing.get("metadatas", []))
    existing_by_slot: dict[tuple[str, str, str, str], list[tuple[str, dict]]] = {}
    for existing_id, metadata in zip(existing_ids, existing_metadatas):
        metadata = metadata or {}
        slot = _document_slot(metadata)
        existing_by_slot.setdefault(slot, []).append((existing_id, metadata))

    current_slots: set[tuple[str, str, str, str]] = set()
    current_sources: set[str] = set()

    for document in documents:
        content_digest = _content_hash(document.page_content)
        document.metadata["content_hash"] = content_digest
        document_id = _document_id(document)
        slot = _document_slot(document.metadata)
        current_slots.add(slot)
        current_sources.add(slot[0])
        slot_records = existing_by_slot.get(slot, [])
        matching = [item for item in slot_records if item[1].get("content_hash") == content_digest]
        if matching:
            skipped += 1
            continue

        stale_ids = [existing_id for existing_id, _ in slot_records]
        if stale_ids:
            vector_store.delete(ids=stale_ids)
            updated += len(stale_ids)

        vector_store.add_documents([document], ids=[document_id])
        added += 1

    stale_ids = []
    for slot, records in existing_by_slot.items():
        source = slot[0]
        if source in current_sources and slot not in current_slots:
            stale_ids.extend(existing_id for existing_id, _ in records)
        elif source and source not in current_sources:
            stale_ids.extend(existing_id for existing_id, _ in records)
    if stale_ids:
        vector_store.delete(ids=stale_ids)
        removed = len(stale_ids)

    return {
        "added": added,
        "skipped": skipped,
        "updated": updated,
        "removed": removed,
        "persist_directory": str(get_settings().vector_db_path),
    }


def _document_slot(metadata: dict[str, Any]) -> tuple[str, str, str, str]:
    """Return the stable location key used for incremental synchronization."""

    return (
        str(metadata.get("source", "")),
        str(metadata.get("page_start", "")),
        str(metadata.get("page_end", "")),
        str(metadata.get("chunk_index", "")),
    )


def reset_vector_store() -> None:
    """Delete the local Chroma persistence directory."""

    _cached_vector_store.cache_clear()
    clear_embedding_model_cache()
    vector_db_path = Path(get_settings().vector_db_path)
    if vector_db_path.exists():
        shutil.rmtree(vector_db_path)
        logger.info("Removed vector store directory: %s", vector_db_path)


def vector_store_count() -> int:
    """Return the number of stored Chroma records."""

    vector_store = create_or_load_vector_store()
    return int(vector_store._collection.count())

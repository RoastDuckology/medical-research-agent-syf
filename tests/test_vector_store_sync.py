"""Tests for incremental Chroma synchronization without a real Chroma process."""

from langchain_core.documents import Document

from rag import vector_store


class FakeVectorStore:
    def __init__(self, records=None):
        self.records = records or {}
        self.deleted = []

    def get(self, **kwargs):
        return {
            "ids": list(self.records),
            "metadatas": [item.metadata for item in self.records.values()],
        }

    def delete(self, ids):
        self.deleted.extend(ids)
        for identifier in ids:
            self.records.pop(identifier, None)

    def add_documents(self, documents, ids):
        for document, identifier in zip(documents, ids):
            self.records[identifier] = document


def document(source, chunk_index, content):
    return Document(
        page_content=content,
        metadata={"source": source, "chunk_index": chunk_index, "page_start": "", "page_end": ""},
    )


def test_index_documents_removes_deleted_chunks(monkeypatch):
    old = document("notes.md", 0, "old")
    old.metadata["content_hash"] = vector_store._content_hash(old.page_content)
    store = FakeVectorStore({"old-id": old})
    monkeypatch.setattr(vector_store, "create_or_load_vector_store", lambda: store)
    monkeypatch.setattr(vector_store, "_document_id", lambda doc: "new-id")

    stats = vector_store.index_documents([])

    assert stats["removed"] == 1
    assert store.records == {}


def test_index_documents_updates_changed_chunk_without_duplicates(monkeypatch):
    old = document("notes.md", 0, "old")
    old.metadata["content_hash"] = vector_store._content_hash(old.page_content)
    store = FakeVectorStore({"old-id": old})
    new = document("notes.md", 0, "new")
    monkeypatch.setattr(vector_store, "create_or_load_vector_store", lambda: store)
    monkeypatch.setattr(vector_store, "_document_id", lambda doc: "new-id")

    stats = vector_store.index_documents([new])

    assert stats["updated"] == 1
    assert stats["added"] == 1
    assert list(store.records) == ["new-id"]
    assert store.records["new-id"].page_content == "new"

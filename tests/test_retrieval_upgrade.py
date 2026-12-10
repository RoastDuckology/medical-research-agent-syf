from langchain_core.documents import Document

from rag.pipeline import RetrievalPipeline
from rag.cross_encoder import cross_encoder_rerank


class Store:
    def __init__(self):
        self.docs = [Document(page_content="stereo exact terminology", metadata={"source": "a", "filename": "a.pdf"}),
                     Document(page_content="a semantic paraphrase", metadata={"source": "b", "filename": "b.pdf"})]
        self.filters = []

    def similarity_search_with_score(self, query, k, filter):
        self.filters.append(filter)
        return [(self.docs[1], 0.01), (self.docs[0], 0.4)]

    def get(self, where, include):
        self.filters.append(where)
        return {"documents": [d.page_content for d in self.docs], "metadatas": [d.metadata for d in self.docs]}


def test_rrf_promotes_document_supported_by_both_routes():
    store = Store()
    output = RetrievalPipeline(store, 2, fusion="rrf", recency=False).retrieve("stereo", expand=False)
    assert output[0]["filename"] == "a.pdf"
    assert output[0]["fusion_score"] > output[1]["fusion_score"]


def test_paper_filter_is_applied_to_dense_and_keyword():
    store = Store()
    RetrievalPipeline(store, 2, paper_id="1234", document_types=("paper_pdf",)).retrieve("stereo", expand=False)
    assert all(value == {"$and": [{"document_type": "paper_pdf"}, {"arxiv_id": "1234"}]} for value in store.filters)


def test_cross_encoder_scores_pairs_without_overwriting_memory_score(monkeypatch):
    pairs = []
    class Model:
        def predict(self, value, **kwargs):
            pairs.extend(value)
            return [-3.0, 8.0]
    monkeypatch.setattr("rag.cross_encoder._model", lambda name: Model())
    candidates = [{"document": Document(page_content="one"), "memory_score": 0.9},
                  {"document": Document(page_content="two"), "memory_score": 0.2}]
    result = cross_encoder_rerank("question", candidates, 1)
    assert pairs == [("question", "one"), ("question", "two")]
    assert result[0]["document"].page_content == "two"
    assert result[0]["memory_score"] == 0.2

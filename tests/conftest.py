"""Shared fixtures."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag import document_registry, vector_store


@pytest.fixture(autouse=True)
def empty_caches():
    """Every test starts with empty in-memory caches, so no test sees another's results."""
    from rag import embeddings, retriever
    embeddings.query_cache.clear()
    retriever.results_cache.clear()
    yield


@pytest.fixture
def index_doc(tmp_path, monkeypatch):
    """
    A temp index, and a function that adds a document to it and returns its
    chunks exactly as retrieval hands them to generate_answer (with chunk_id
    and privacy). Needed since generate_answer re-checks every excerpt against
    the live index before sending it.
    """
    monkeypatch.setattr(vector_store, "STORE_DIR", tmp_path)
    monkeypatch.setattr(vector_store, "EMBEDDINGS_FILE", tmp_path / "embeddings.npy")
    monkeypatch.setattr(vector_store, "METADATA_FILE", tmp_path / "metadata.json")
    monkeypatch.setattr(document_registry, "STORE_DIR", tmp_path)
    monkeypatch.setattr(document_registry, "REGISTRY_FILE", tmp_path / "documents.json")

    def add(doc_id: str, texts: list[str], privacy: str = "public") -> list[dict]:
        chunks = [{"doc_name": f"{doc_id}.pdf", "page": i + 1, "text": t, "doc_id": doc_id} for i, t in enumerate(texts)]
        vector_store.add_chunks(chunks, [np.ones(384, dtype=np.float32).tolist()] * len(chunks))
        document_registry.add(doc_id, f"{doc_id}.pdf", privacy, f"{doc_id}.pdf")
        _, metadata = vector_store._load()
        return [{**vector_store.result_fields(m), "privacy": privacy} for m in metadata if m["doc_id"] == doc_id]

    return add


@pytest.fixture
def finance_index(tmp_path, monkeypatch):
    """
    A temp index holding the reports in tests/finance_docs.py. Fixed vectors
    stand in for the embedding model and reranking is off, so nothing downloads.
    """
    from rag import retriever, settings
    from tests import finance_docs

    monkeypatch.setattr(vector_store, "STORE_DIR", tmp_path)
    monkeypatch.setattr(vector_store, "EMBEDDINGS_FILE", tmp_path / "embeddings.npy")
    monkeypatch.setattr(vector_store, "METADATA_FILE", tmp_path / "metadata.json")
    monkeypatch.setattr(document_registry, "STORE_DIR", tmp_path)
    monkeypatch.setattr(document_registry, "REGISTRY_FILE", tmp_path / "documents.json")
    monkeypatch.setattr(retriever, "embed_query", lambda q: np.ones(384).tolist())
    monkeypatch.setattr(settings, "RERANK_ENABLED", False)
    for name, (privacy, pages) in finance_docs.DOCS.items():
        finance_docs.add_document(name, privacy, pages)
    return tmp_path

"""
The in-memory caches (rag/cache.py): question embeddings and Public-only
search results. Each numbered section is an item from the caching BRD.
A hit is proven by counting how often the real work runs, not by output alone.
"""
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag import cache, document_registry, embeddings, retriever, settings, vector_store
from rag.agent_tools import new_context, run_tool
from rag.cache import TTLCache
from tests.finance_docs import ALL_IDS, doc_id

NW, CB, BUDGET, BOARD = (doc_id(n) for n in (
    "northwind_robotics_2024.pdf", "cobalt_harbor_2024.pdf", "household_budget.pdf", "board_forecast.pdf"))
PUBLIC = {NW, CB}


@pytest.fixture
def searches(finance_index, monkeypatch):
    """Counts real searches (semantic + BM25 + fusion) behind retrieve_with_info."""
    calls = []
    real = retriever.search
    monkeypatch.setattr(retriever, "search", lambda *a, **k: calls.append(a[0]) or real(*a, **k))
    return calls


def ask(question="Total revenue FY2024", doc_ids=PUBLIC, **kwargs):
    return retriever.retrieve_with_info(question, doc_ids=doc_ids, **kwargs)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(cache.time, "monotonic", c)
    return c


# ── 1-3. Miss, hit, different question ──────────────────────────────────────

def test_first_search_is_a_miss_and_the_repeat_a_hit(searches):
    first, info1 = ask()
    again, info2 = ask()
    assert info1["cache"] == "miss" and info2["cache"] == "hit"
    assert len(searches) == 1
    assert again == first  # same chunk IDs, document IDs, pages and text


def test_hit_keeps_sources_intact(searches):
    first, _ = ask()
    again, _ = ask()
    keys = ("chunk_id", "doc_id", "doc_name", "page", "pages", "privacy")
    assert [{k: c[k] for k in keys} for c in again] == [{k: c[k] for k in keys} for c in first]


def test_changing_a_returned_result_does_not_change_the_cache(searches):
    first, _ = ask()
    first[0]["text"] = "tampered"
    again, _ = ask()
    assert again[0]["text"] != "tampered"


def test_different_question_is_a_miss(searches):
    ask("Total revenue FY2024")
    _, info = ask("Net income FY2023")
    assert info["cache"] == "miss" and len(searches) == 2


# ── 4. Expiry ───────────────────────────────────────────────────────────────

def test_expired_search_result_is_not_returned(searches, clock):
    ask()
    clock.now += settings.RETRIEVAL_CACHE_TTL_S + 1
    _, info = ask()
    assert info["cache"] == "miss" and len(searches) == 2


def test_entry_expires_exactly_after_its_ttl(clock):
    c = TTLCache("t", 10, ttl_s=5)
    c.put("k", 1)
    clock.now += 4.9
    assert c.get("k") == 1
    clock.now += 0.2
    assert c.get("k") is None and c.stats()["entries"] == 0


# ── 5-7. Deletion, reclassification, access checked first ───────────────────

def test_deleted_document_never_comes_back_from_the_cache(searches):
    before, _ = ask()
    assert any(c["doc_id"] == NW for c in before)
    vector_store.remove_document(NW)
    document_registry.remove(NW)
    after, info = ask()
    assert info["cache"] == "miss"
    assert not any(c["doc_id"] == NW for c in after)


def test_reclassified_document_never_comes_back_from_the_cache(searches):
    ask()
    document_registry.add(NW, "northwind_robotics_2024.pdf", "restricted", "x")
    after, _ = ask()
    assert not any(c["doc_id"] == NW for c in after)
    assert len(searches) == 2


def test_made_personal_stops_caching(searches):
    ask()
    document_registry.add(NW, "northwind_robotics_2024.pdf", "personal", "x")
    ask()
    ask()
    assert len(searches) == 3  # both searches after the change ran for real


def test_rebuilt_index_with_the_same_documents_is_a_miss(searches):
    """A re-index (say, new chunk settings) keeps every document allowed, so only the index stamp can tell."""
    ask()
    vector_store.add_chunks([{"doc_name": "northwind_robotics_2024.pdf", "page": 3, "doc_id": NW,
                              "text": "Total revenue FY2024 restated: 415.0"}], [[1.0] * 384])
    results, info = ask()
    assert info["cache"] == "miss" and any("415.0" in c["text"] for c in results)


def test_unauthorized_scope_is_rejected_before_any_lookup(searches, monkeypatch):
    monkeypatch.setattr(retriever, "_cache_get", lambda key: pytest.fail("cache consulted"))
    results, info = ask(doc_ids={BOARD})
    assert results == [] and info["cache"] == "off" and searches == []


def test_a_different_document_scope_never_reuses_results(searches):
    ask(doc_ids={NW})
    results, info = ask(doc_ids={CB})
    assert info["cache"] == "miss"
    assert {c["doc_id"] for c in results} == {CB}


# ── 8-9. Model and settings are part of the key ─────────────────────────────

def test_embedding_cache_hit_and_model_change(monkeypatch):
    calls = []
    monkeypatch.setattr(embeddings, "embed_texts", lambda texts, **k: calls.append(texts) or [[0.1, 0.2]])
    assert embeddings.embed_query("revenue") == embeddings.embed_query("revenue") == [0.1, 0.2]
    assert len(calls) == 1
    embeddings.embed_query("net income")
    assert len(calls) == 2
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "another-model")
    embeddings.embed_query("revenue")
    assert len(calls) == 3


def test_embedding_cache_expires(monkeypatch, clock):
    calls = []
    monkeypatch.setattr(embeddings, "embed_texts", lambda texts, **k: calls.append(texts) or [[0.1]])
    embeddings.embed_query("revenue")
    clock.now += settings.EMBEDDING_CACHE_TTL_S + 1
    embeddings.embed_query("revenue")
    assert len(calls) == 2


@pytest.mark.parametrize("change", [
    {"mode": "bm25"},
    {"top_k": 3},
    {"rerank": True},
])
def test_search_options_make_new_keys(searches, monkeypatch, change):
    monkeypatch.setattr(retriever.reranker, "rerank",
                        lambda q, r, k: ([{**c, "original_rank": i, "final_rank": i} for i, c in enumerate(r[:k], 1)],
                                         {"reranked": True, "fallback": None, "seconds": 0.0}))
    ask(rerank=False)
    _, info = ask(**{"rerank": False, **change})
    assert info["cache"] == "miss"


@pytest.mark.parametrize("name, value", [
    ("RRF_K", 10), ("HYBRID_DEPTH", 5), ("RERANK_MODEL_REVISION", "y")])
def test_settings_changes_make_new_keys(searches, monkeypatch, name, value):
    ask()
    monkeypatch.setattr(settings, name, value)
    _, info = ask()
    assert info["cache"] == "miss"


def test_embedding_model_change_refuses_instead_of_serving_old_results(searches, monkeypatch):
    ask()
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "another-model")
    with pytest.raises(vector_store.IndexOutdatedError):
        ask()


def test_reranker_fallback_is_not_cached(searches, monkeypatch):
    monkeypatch.setattr(retriever.reranker, "rerank",
                        lambda q, r, k: (r[:k], {"reranked": False, "fallback": "timeout", "seconds": 5.0}))
    ask(rerank=True)
    _, info = ask(rerank=True)
    assert info["cache"] == "miss" and len(searches) == 2


# ── 10. Personal and Restricted are never cached ────────────────────────────

def test_search_including_a_personal_document_is_never_cached(searches):
    ask(doc_ids={NW, BUDGET})
    _, info = ask(doc_ids={NW, BUDGET})
    assert info["cache"] == "off" and len(searches) == 2
    assert retriever.results_cache.stats()["entries"] == 0


def test_normal_chat_scope_with_a_personal_document_is_never_cached(searches):
    ask(doc_ids=None)  # chat searches every Public and Personal document
    ask(doc_ids=None)
    assert len(searches) == 2 and retriever.results_cache.stats()["entries"] == 0


def test_nothing_restricted_is_ever_stored(searches):
    ask(doc_ids=set(ALL_IDS))
    ask(doc_ids={NW, BOARD})
    stored = [v for _, v in retriever.results_cache._data.values()]
    assert all(c["privacy"] == "public" for results, _ in stored for c in results)
    assert not any(c["doc_id"] == BOARD for results, _ in stored for c in results)


# ── 11-13. Size limit, concurrency, failures ────────────────────────────────

def test_size_limit_evicts_the_least_recently_used():
    c = TTLCache("t", max_entries=2, ttl_s=60)
    c.put("a", 1)
    c.put("b", 2)
    c.get("a")          # "a" is now the most recently used
    c.put("c", 3)
    assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3
    assert c.stats()["entries"] == 2 and c.stats()["evictions"] == 1


def test_concurrent_use_keeps_the_cache_consistent():
    c = TTLCache("t", max_entries=50, ttl_s=60)
    errors = []

    def work(n):
        try:
            for i in range(500):
                c.put((n, i % 80), [n, i])
                value = c.get((n, i % 80))
                assert value is None or value[0] == n
        except Exception as e:  # noqa: BLE001 - any failure here is the test failing
            errors.append(e)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stats = c.stats()
    assert not errors and stats["entries"] <= 50 and stats["hits"] + stats["misses"] == 8 * 500


def test_broken_search_cache_falls_back_to_a_normal_search(searches, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("cache broke")
    monkeypatch.setattr(retriever.results_cache, "get", broken)
    monkeypatch.setattr(retriever.results_cache, "put", broken)
    results, _ = ask()
    assert results and len(searches) == 1


def test_broken_embedding_cache_falls_back_to_embedding(monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("cache broke")
    monkeypatch.setattr(embeddings.query_cache, "get", broken)
    monkeypatch.setattr(embeddings.query_cache, "put", broken)
    monkeypatch.setattr(embeddings, "embed_texts", lambda texts, **k: [[0.5]])
    assert embeddings.embed_query("revenue") == [0.5]


def test_caching_can_be_switched_off(searches, monkeypatch):
    monkeypatch.setattr(settings, "CACHE_ENABLED", False)
    ask()
    _, info = ask()
    assert info["cache"] == "off" and len(searches) == 2


def test_stats_hold_counts_not_questions(searches):
    ask("a very private sounding question about revenue")
    stats = retriever.results_cache.stats()
    assert "private" not in str(stats) and stats["entries"] == 1 and stats["approx_bytes"] > 0


# ── Financial agent ─────────────────────────────────────────────────────────

def test_agent_search_still_checks_access_on_a_cache_hit(searches):
    ctx = new_context(ALL_IDS)
    query = {"query": "total revenue"}
    assert run_tool("search_documents", query, ctx)["ok"]
    document_registry.add(NW, "northwind_robotics_2024.pdf", "restricted", "x")
    fresh = new_context(ALL_IDS)  # a new question, so the per-question de-duplication doesn't apply
    out = run_tool("search_documents", query, fresh)
    assert out["ok"] and not any(r["filename"] == "northwind_robotics_2024.pdf" for r in out["result"]["results"])


def test_agent_personal_scope_is_never_cached(searches):
    ctx = new_context(ALL_IDS, personal_approved=True)
    run_tool("search_documents", {"query": "savings"}, ctx)
    assert retriever.results_cache.stats()["entries"] == 0

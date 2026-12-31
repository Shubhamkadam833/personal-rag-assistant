"""
retriever.py — turns a question into the most relevant document chunks.

SEARCH MODES (rag/settings.py SEARCH_MODE, or the `mode` argument):
  semantic — embeddings + cosine similarity: finds chunks with the same
             MEANING, even in different words.
  bm25     — keyword scoring (rag/bm25.py): finds chunks with the same
             WORDS, good for names, codes and numbers.
  hybrid   — runs both and merges them with Reciprocal Rank Fusion (RRF).

RERANKING (optional, rag/reranker.py):
  Search fetches RERANK_CANDIDATES results instead of top_k; a local
  cross-encoder re-reads each next to the question and keeps the best top_k.
  If it fails, the search order is used and the reason is reported.

RECIPROCAL RANK FUSION:
  Each method's list gives a chunk 1 / (RRF_K + rank) points; points are
  summed. A chunk ranked well by both methods beats one ranked first by only
  one. It uses positions, not raw scores, because a cosine similarity and a
  BM25 score are on different scales and can't be compared directly.

PRIVACY ENFORCEMENT (not just requested in the system prompt — enforced here):
  Chunks from "restricted" documents are never ranked, in any mode: every
  search only looks at registered Public and Personal documents.
  generate_answer() never receives a Restricted chunk, so it structurally
  cannot be sent to the Claude API, regardless of what any prompt says.
  Filtering before ranking (not after) also means a large Restricted document
  can't push allowed answers out of the results. A chunk with no registry
  record (indexed before privacy classification existed) is excluded the same
  way — fail closed rather than assume it is safe to send.

  "Personal" documents are NOT filtered here: that privacy level requires a
  user approval step, which only makes sense in the UI (app.py), not inside a
  pure search function.
"""

import logging
import re
import time

from rag import bm25, document_registry, reranker, settings, vector_store
from rag.cache import TTLCache
from rag.embeddings import embed_query
from rag.query_rewriter import condense_question

log = logging.getLogger(__name__)

# Public-only search results; see _cache_key for what makes two searches "the same".
results_cache = TTLCache("search results (Public only)", settings.RETRIEVAL_CACHE_MAX, settings.RETRIEVAL_CACHE_TTL_S)


def retrieve(
    question: str,
    top_k: int = 5,
    history: list[dict] | None = None,
    mode: str | None = None,
    rerank: bool | None = None,
    candidates: int | None = None,
) -> list[dict]:
    """The chunks from retrieve_with_info(), without the info."""
    return retrieve_with_info(question, top_k, history, mode, rerank, candidates)[0]


def retrieve_with_info(
    question: str,
    top_k: int = 5,
    history: list[dict] | None = None,
    mode: str | None = None,
    rerank: bool | None = None,
    candidates: int | None = None,
    doc_ids: set[str] | None = None,
) -> tuple[list[dict], dict]:
    """
    Given a question, return the top_k most relevant document chunks, and
    info about how they were found. `doc_ids` limits the search to those
    documents; it can only narrow the privacy filter, never widen it.

    Each chunk has: text, doc_id, doc_name, page, pages, section, chunk_id,
    privacy, original_rank, final_rank, the score of the method that found
    it, and rerank_score when reranked.
    info = {mode, reranked, rerank_fallback, candidates, retrieval_ms, rerank_ms}

    `mode`, `rerank` and `candidates` default to rag/settings.py. When
    `history` is given, the question is first rewritten to stand alone so that
    follow-ups like "what about the prior year?" search for the right thing.

    Restricted and unclassified (legacy) chunks are never returned or
    reranked — see the module docstring.
    """
    mode = mode or settings.SEARCH_MODE
    if mode not in settings.SEARCH_MODES:
        raise ValueError(f"unknown search mode {mode!r}; use one of {settings.SEARCH_MODES}")
    rerank = settings.RERANK_ENABLED if rerank is None else rerank
    candidates = settings.RERANK_CANDIDATES if candidates is None else candidates
    info = {"mode": mode, "reranked": False, "rerank_fallback": None, "candidates": 0,
            "retrieval_ms": 0.0, "rerank_ms": 0.0, "cache": "off"}

    # Only registered Public and Personal documents may be ranked at all.
    privacy = {doc_id: rec["privacy"] for doc_id, rec in document_registry.list_all().items()}
    allowed_ids = {doc_id for doc_id, level in privacy.items() if level in ("public", "personal")}
    if doc_ids is not None:
        allowed_ids &= set(doc_ids)
    if not allowed_ids:
        return [], info

    search_question = normalize_fiscal_years(condense_question(question, history))
    # Looked up only after the privacy filter above, so a hit can't widen access.
    cacheable = settings.CACHE_ENABLED and all(privacy[d] == "public" for d in allowed_ids)
    key = _cache_key(search_question, top_k, mode, rerank, candidates, allowed_ids, privacy) if cacheable else None
    if key is not None:
        start = time.perf_counter()
        hit = _cache_get(key)
        if hit is not None:
            results, cached_info = hit
            return results, {**cached_info, "cache": "hit", "rerank_ms": 0.0,
                             "retrieval_ms": round((time.perf_counter() - start) * 1000, 1)}
        info["cache"] = "miss"
    start = time.perf_counter()
    results = search(search_question, max(top_k, candidates) if rerank else top_k, mode, allowed_ids)
    info.update(candidates=len(results), retrieval_ms=round((time.perf_counter() - start) * 1000, 1))

    if rerank:
        results, rinfo = reranker.rerank(search_question, results, top_k)
        info.update(reranked=rinfo["reranked"], rerank_fallback=rinfo["fallback"],
                    rerank_ms=round(rinfo["seconds"] * 1000, 1))
    else:
        results = [{**c, "original_rank": i, "final_rank": i} for i, c in enumerate(results[:top_k], start=1)]

    for chunk in results:
        chunk["privacy"] = privacy[chunk["doc_id"]]
    # A reranker fallback is a degraded result: don't keep serving it for 10 minutes.
    if key is not None and not info["rerank_fallback"]:
        _cache_put(key, (results, info))
    return results, info


def _cache_key(question, top_k, mode, rerank, candidates, allowed_ids, privacy) -> tuple:
    """
    Everything that can change a search's results. The index-file and registry
    stamps change on every upload, delete, reclassification and re-index, so
    older entries simply stop matching. The privacy map is included too, so a
    reclassification invalidates entries even if a file stamp were reused.
    """
    return (question, top_k, mode, rerank, candidates if rerank else None,
            frozenset(allowed_ids), tuple(sorted(privacy.items())),
            vector_store._stamp(), _registry_stamp(),
            settings.EMBEDDING_MODEL, settings.RRF_K, settings.HYBRID_DEPTH,
            settings.RERANK_MODEL, settings.RERANK_MODEL_REVISION, settings.RERANK_MAX_LENGTH)


def _registry_stamp() -> tuple:
    try:
        st = document_registry.REGISTRY_FILE.stat()
        return (str(document_registry.REGISTRY_FILE), st.st_mtime_ns, st.st_size, st.st_ino)
    except FileNotFoundError:
        return (str(document_registry.REGISTRY_FILE), None)


def _cache_get(key):
    try:
        return results_cache.get(key)
    except Exception:
        log.exception("search cache lookup failed; searching normally")
        return None


def _cache_put(key, value) -> None:
    try:
        results_cache.put(key, value)
    except Exception:
        log.exception("search cache store failed")


_FISCAL_YEAR = re.compile(r"\b(?:fiscal(?:\s+year)?\s+(\d{4})|FY\s?'?(\d{4}|\d{2}))\b", re.IGNORECASE)


def normalize_fiscal_years(question: str) -> str:
    """
    Write every fiscal year the way report tables do, for searching only:
    "fiscal year 2024", "fiscal 2024", "FY 2024", "FY24" -> "FY2024".

    WHY: tables say "FY2024", people type "fiscal year 2024", and the reranker
    doesn't know they're the same; it ranked prose repeating "fiscal year
    2024" above the table holding the figure. Claude still receives the
    question exactly as typed. Alternatives and measurements:
    docs/fiscal_year_wording_report.md.
    """
    def as_fy(m: re.Match) -> str:
        year = m.group(1) or m.group(2)
        return f"FY{year}" if len(year) == 4 else f"FY20{year}"

    return _FISCAL_YEAR.sub(as_fy, question)


def search(question: str, top_k: int, mode: str, allowed_ids: set[str]) -> list[dict]:
    """The top_k chunks of one search mode, among allowed documents only. No reranking."""
    if mode == "semantic":
        return vector_store.search(embed_query(question), top_k=top_k, allowed_doc_ids=allowed_ids)
    if mode == "bm25":
        return bm25.search(question, top_k=top_k, allowed_doc_ids=allowed_ids)
    depth = max(top_k, settings.HYBRID_DEPTH)
    return rrf_fuse([
        vector_store.search(embed_query(question), top_k=depth, allowed_doc_ids=allowed_ids),
        bm25.search(question, top_k=depth, allowed_doc_ids=allowed_ids),
    ])[:top_k]


def rrf_fuse(ranked_lists: list[list[dict]], k: int | None = None) -> list[dict]:
    """
    Merge ranked result lists into one, by Reciprocal Rank Fusion.
    A chunk found by several lists appears once, keeping every list's fields
    plus `rrf_score`. Ties keep first-seen order, so results are repeatable.
    """
    k = settings.RRF_K if k is None else k
    scores: dict[str, float] = {}
    merged: dict[str, dict] = {}
    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, start=1):
            cid = chunk["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1 / (k + rank)
            merged[cid] = {**chunk, **merged.get(cid, {})}
    order = sorted(merged, key=lambda cid: -scores[cid])  # stable sort: ties stay in first-seen order
    return [{**merged[cid], "rrf_score": round(scores[cid], 6)} for cid in order]

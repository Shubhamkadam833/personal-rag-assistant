# Phase 7 — Caching repeated work

## In one paragraph

Asking the same question again used to repeat the whole search: embedding the question, semantic search, BM25, fusion and reranking, about 1.1 seconds. Two small in-memory caches now remember recent work. A repeated question's search takes **under 1 ms instead of about 1.2 s**, with results identical to a fresh search. Only searches limited to **Public** documents are cached. Anything touching a Personal document is searched fresh every time, and Restricted documents are never searched at all. The caches save time, not money: searching is local, so the number of Claude calls and their cost don't change.

## Concepts in plain English

| Term | What it means here |
|---|---|
| **Cache hit** | The result was already stored and still valid, so it's reused without redoing the work. |
| **Cache miss** | It wasn't stored, or had expired, so the work is done and the result stored. |
| **Cache key** | Everything that makes two requests "the same". If anything in the key differs, it's a miss. |
| **TTL** (time to live) | How long a stored result stays valid: 60 minutes for question embeddings, 10 minutes for search results. |
| **Invalidation** | Making stored results stop counting when what they were based on changes, such as an upload, deletion, reclassification or re-index. |
| **Eviction** | When a cache is full, the entry used least recently is dropped to make room. |
| **Memory usage** | Caches live in the app's memory, are capped in size, and are gone when the app restarts. Nothing is written to disk. |

## What was already cached

The parsed index and BM25 word counts stay in memory until the index files change. The embedding model and reranker are loaded once. The agent skips a repeated identical search within one question. None of these remember questions or results between questions.

## What changed

1. **`rag/cache.py`:** a small cache with a size limit, an expiry time and a lock, so simultaneous requests can't corrupt it. Standard library only. Stored values are copied in and out, so a caller changing a result can't change what's stored. Any error inside the cache is treated as a miss, so the app falls back to normal work.
2. **Question embeddings** (`rag/embeddings.py`):
   - The key is the embedding model name plus the exact question text.
   - Valid for 60 minutes; at most 512 entries (about 6.5 MB).
   - Document vectors are not cached here: they already live in the stored index.
3. **Search results** (`rag/retriever.py`), valid for 10 minutes, at most 128 entries (about 1.2 MB):
   - **Permissions come first.** The privacy filter runs before any lookup. A Restricted-only scope returns nothing and never touches the cache.
   - **Public only.** A search is cached only if *every* document it may search is Public. Any Personal document in scope means no lookup and no storing.
   - **Key:** the search wording (after follow-up rewriting), the document set, the privacy level of every registered document, result count, search mode, reranking on or off with its candidate count, model and pinned version, RRF settings, the embedding model, and fingerprints of the index files and the document registry.
   - **Invalidation:** an upload, deletion, reclassification or re-index changes those fingerprints or the privacy map. Every older entry then stops matching and ages out. This is deliberately coarse: everything is invalidated rather than one document's entries, so nothing stale can slip through.
   - **Degraded results aren't kept.** If the reranker timed out and the search order was used, the result isn't cached.
   - Chunk IDs, document IDs, pages and privacy labels come back exactly as from a fresh search.
4. **Financial agent:** the three tools are unchanged. Their searches go through the same function, so a question over Public documents can reuse results, and Personal scopes are never cached. Permissions are still re-checked before every request to Claude.
5. **Developer diagnostics:** a sidebar toggle, off by default. It shows hits, misses, hit rate, entries, approximate memory, expiry times, and the last question's search and total time. It shows counts only, never question text or excerpts.
6. **Settings** (`rag/settings.py`): `CACHE_ENABLED` (env `RAG_CACHE_ENABLED=0` switches it off), `EMBEDDING_CACHE_TTL_S`, `EMBEDDING_CACHE_MAX`, `RETRIEVAL_CACHE_TTL_S`, `RETRIEVAL_CACHE_MAX`.

## Measured results

`evaluation/cache_benchmark.py`: 45 retrieval-benchmark questions on synthetic corpus v4, default search (hybrid + rerank), local machine. Each question was asked twice with caching off and twice with it on.

| Pass | Mean | p50 | p95 | Recall@5 | Cache hits |
|---|---|---|---|---|---|
| Cache off, first | 1,127 ms | 1,128 ms | 1,211 ms | 0.9778 | 0 / 45 |
| Cache off, repeat | 1,212 ms | 1,219 ms | 1,451 ms | 0.9778 | 0 / 45 |
| Cache on, first | 1,112 ms | 1,123 ms | 1,259 ms | 0.9778 | 1 / 45 |
| **Cache on, repeat** | **0.8 ms** | **0.8 ms** | **1.0 ms** | **0.9778** | **45 / 45** |

- **Repeated questions:** 99.9% faster on average and at p95, against a target of at least 50%.
- **Correctness:** every cached result matched the uncached search exactly (same chunks, same order), and Recall@5 is unchanged.
- **New questions:** no faster, as expected. The one hit on the first pass is a duplicate question in the dataset.
- **Embedding alone:** 15.7 ms the first time, 0.3 ms on a repeat. Reranking is where the time goes, so the embedding cache on its own is a small gain.
- **Memory:** 44 cached searches took about 404 KB; 44 question embeddings about 551 KB.
- **Claude calls:** 0 in every pass, before and after.

## Decisions

- **Whole-answer caching (BR-005): not built.** An answer depends on the conversation so far, the excerpts, the model and prompt version, and the answer check. Reusing one safely needs all of that in the key, and a mistake would show a confidently wrong or out-of-date answer. The likely saving is one Claude call for an exact repeat. Evaluated and declined; the BRD keeps it off by default anyway.
- **Claude's prompt caching (BR-006): investigated, not enabled.** It's a separate feature on Anthropic's side that makes resending the same opening part of a request cheaper. The agent resends its tools and conversation each round, so it could lower agent cost. Measuring it means paid API calls, so it waits for separate approval.

## Honest limits

- **The normal chat benefits only when no Personal document is uploaded.** Chat searches every Public and Personal document, so one Personal upload means chat searches are never cached. Agent Mode, which defaults to Public documents, benefits either way.
- **Full answer time** wasn't re-measured with real Claude calls. A repeated question still waits for Claude to write the answer. The saving is the search part, about 1.1 s.
- **Real-world hit rate is unknown.** It depends on how often the same question is asked within 10 minutes.
- **The embedding model is identified by name,** since it isn't pinned to a version as the reranker is. Changing the model makes the stored index outdated anyway, and search refuses to run until it's re-indexed.
- **The caches are shared by every browser tab of the same running app.** That's fine for this single-user local app, and only Public search results are kept.

## Reproduce

```powershell
.venv\Scripts\python -m pytest tests/test_caching.py -q
.venv\Scripts\python -m evaluation.cache_benchmark      # free, about 2 minutes
```

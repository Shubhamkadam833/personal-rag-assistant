# Architecture

How a PDF becomes searchable, and how a question becomes an answer. Every box runs on your computer except the two Claude calls.

## Upload (once per PDF)

```
PDF ──► validate ──► extract text ──► chunk ──► clean ──► embed ──► store
        size, pages,  time-limited     paragraph   prompt-     local      embeddings.npy
        signature,    subprocess       150/30      injection   MiniLM     metadata.json
        encryption    (pdf_sandbox)    (text_      scan        (embed-    manifest.json
        (pdf_validator)                chunker)    (prompt_    dings)     documents.json
                                                   guard)                 (vector_store,
                                                                           document_registry)
```

## Question (every time)

```
question
   │
   ├─ follow-up? ─► rewrite to stand alone ............ Claude Haiku
   │               (skipped once the chat holds a Personal answer: no Claude call before approval)
   │
   ▼
fiscal years written the way tables write them ........... retriever.normalize_fiscal_years
   │    ("fiscal year 2024" -> "FY2024"; for searching only, Claude gets your wording)
   ▼
privacy filter: only Public + Personal documents ......... retriever.py
   │            (Restricted are removed BEFORE ranking)
   ▼
search, 20 candidates ..................................... retriever.search
   ├─ semantic: cosine similarity on embeddings ........... vector_store.py
   ├─ bm25:     keyword scoring on the same chunks ........ bm25.py
   └─ hybrid:   both, merged by Reciprocal Rank Fusion .... retriever.rrf_fuse   ◄ default
   │
   ▼
rerank: local cross-encoder re-reads each candidate ....... reranker.py         ◄ default on
   │    next to the question; keeps the best 5
   │    (fails safe: on error/timeout, keeps search order and says so)
   ▼
Personal excerpts? ─► ask the user before sending ......... app.py + privacy_gate.py
   │
   ▼
re-check each excerpt against the live index .............. citation_check.current_chunks
   │    (deleted, changed or now-Restricted documents are dropped, never sent)
   ▼
answer with built-in citations: each sentence ............. Claude Sonnet (answer_generator.py)
   │    comes back with the exact passage it relied on
   ▼
check every citation and figure ........................... citation_check.py
   │    valid?     the quote is really inside an excerpt we sent
   │    supported? every number in the sentence is in its quote
   │    nothing backed ─► safe "couldn't verify" message instead of the answer
   ▼
answer with [n] markers + answer check + sources with quotes
     + optional Evidence details (method, rank changes, timings)
```

## Agent Mode question (rag/agent.py)

```
question + documents picked for it (Public, or Personal after approval)
   │
   ▼
┌─ round (at most 3) ──────────────────────────────────────────────┐
│ check: time left, token budget, every document still allowed ... fail closed: stop, send nothing
│    ▼                                                              │
│ Claude replies with tool calls, or the answer .......... Claude Sonnet 5.5
│    ▼                                                              │
│ Python runs each tool call (at most 8 per question) .... agent_tools.py
│    search_documents    the normal search, limited to the picked documents
│    calculate_growth    evidence checked, then exact decimal arithmetic (growth.py)
│    prepare_comparison  growth per company, plus fiscal-year, currency and unit warnings
│    ▼                                                              │
│ results go back as labelled passages (C1, C2…), not real IDs     │
└──────────────────────────────────────────────────────────────────┘
   │ last round: tools switched off, so Claude must answer
   ▼
answer check: every [Cn] was retrieved, every figure is in a cited passage or a tool result
   ▼
answer + figures table + warnings + sources + tool activity (calls, tokens, cost)
```

## Where the settings live

`rag/settings.py` holds them all.

**Changing these makes the index outdated** (the app offers a one-click re-index):
- embedding model
- chunk strategy, size and overlap

**These apply to the next question, with no re-index.** Users can also change them in the sidebar under *Search settings*:
- search mode
- RRF constant and depth
- reranking on/off
- reranker model and timeout
- candidate count
- excerpt count

**Caching** (`docs/caching.md`): `CACHE_ENABLED`, `EMBEDDING_CACHE_TTL_S` (60 min), `EMBEDDING_CACHE_MAX`, `RETRIEVAL_CACHE_TTL_S` (10 min), `RETRIEVAL_CACHE_MAX`. Search results are cached only for Public-only searches, looked up after the privacy filter.

**Agent Mode limits, per question:** `AGENT_MAX_TOOL_CALLS` (8), `AGENT_MAX_CYCLES` (3 requests to Claude), `AGENT_TIMEOUT_S` (120), `AGENT_TOKEN_BUDGET` (80,000 input + output tokens).

## Why each piece exists

| Piece | Plain English | Measured in |
|---|---|---|
| Paragraph chunking | Cut at paragraph breaks so a table row or heading stays with its text | `docs/phase2_chunking_report.md` |
| Hybrid search | Meaning + exact words: catches paraphrases *and* names, codes and years | `docs/phase3_hybrid_search_report.md` |
| Reranking | A slower, closer read of the top 20 that puts the right year and company first | `docs/phase4_reranking_report.md` |
| Privacy filter before ranking | Restricted text can never be ranked, reranked, shown or sent | `tests/test_retriever_privacy.py`, `tests/test_reranker.py` |
| Citation checks | Every source shown is a real passage we sent, and figures must match their quote | `docs/phase5_grounded_answers_report.md`, `tests/test_citations.py` |
| Agent tools in Python | Claude picks the steps; Python does the arithmetic and checks every figure against a retrieved passage | `docs/financial_agent_report.md`, `tests/test_agent_tools.py` |
| Public-only search cache | A repeated question skips search and reranking; anything Personal is always searched fresh | `docs/caching.md`, `tests/test_caching.py` |
| Agent limits and re-checks | Capped calls, rounds, time and tokens; permissions re-checked before every request to Claude | `tests/test_agent.py` |

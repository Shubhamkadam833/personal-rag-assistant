"""
settings.py — one place for the chunking and embedding settings.

Changing any of these makes the stored index "outdated": search refuses it,
and the app offers a one-click re-index from the stored PDFs (rag/reindex.py).
That way vectors from different setups are never mixed.

The chunk settings were chosen with the Phase 2 benchmark; see
docs/phase2_chunking_report.md before changing them.
"""

import os

EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_BATCH_SIZE = 32

CHUNK_STRATEGY = "paragraph"  # "fixed" | "paragraph" | "section" — see docs/chunking.md
CHUNK_SIZE = 150          # words
CHUNK_OVERLAP = 30        # words, must be smaller than CHUNK_SIZE

# Bump when the stored index layout changes, so old indexes are re-built.
INDEX_FORMAT = 2

# Search settings. Changing these needs NO re-index: they only change how the
# stored chunks are ranked. Chosen with the Phase 3 benchmark; see
# docs/phase3_hybrid_search_report.md.
SEARCH_MODES = ("semantic", "bm25", "hybrid")
SEARCH_MODE = "hybrid"   # measured best in Phase 3: same recall as semantic, higher MRR
RRF_K = 60          # standard Reciprocal Rank Fusion constant; larger = flatter
HYBRID_DEPTH = 20   # how many results each method contributes before fusing

# Reranking (Phase 4, rag/reranker.py). Also needs no re-index. A local
# cross-encoder re-reads the top RERANK_CANDIDATES chunks next to the question
# and keeps the best FINAL_K for Claude. See docs/phase4_reranking_report.md.
RERANK_ENABLED = True   # Phase 4 benchmark: better on every metric; ~1 s per question
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
# Pinned commit on huggingface.co, so a changed upload can't swap the model.
RERANK_MODEL_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
RERANK_CANDIDATES = 20   # how many search results the reranker re-reads
FINAL_K = 5              # how many chunks go to Claude
RERANK_MAX_LENGTH = 512  # tokens per question+chunk pair; longer text is cut
RERANK_TIMEOUT_S = 5.0   # slower than this -> use the search order instead

# Financial agent (rag/agent.py). The tool-call and round limits come from the
# agent BRD; the time limit and token budget are per question.
AGENT_MAX_TOOL_CALLS = 8
AGENT_MAX_CYCLES = 3          # requests to Claude per question
AGENT_TIMEOUT_S = 120.0
AGENT_TOKEN_BUDGET = 80_000   # input + output tokens, all rounds together

# In-memory caches (rag/cache.py). Repeated questions reuse earlier work.
# Only searches limited to Public documents are cached; anything touching a
# Personal document is always searched fresh. See docs/caching.md.
CACHE_ENABLED = os.getenv("RAG_CACHE_ENABLED", "1") != "0"
EMBEDDING_CACHE_TTL_S = 60 * 60     # question embeddings
EMBEDDING_CACHE_MAX = 512           # about 13 KB each (measured), so up to ~6.5 MB
RETRIEVAL_CACHE_TTL_S = 10 * 60     # Public-only search results
RETRIEVAL_CACHE_MAX = 128           # about 9 KB each (measured), so up to ~1.2 MB

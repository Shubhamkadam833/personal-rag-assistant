"""
cache_benchmark.py — what the in-memory caches change, measured. Free: no API calls.

Run:   .venv\\Scripts\\python -m evaluation.cache_benchmark

Builds a synthetic corpus into a temp index (your data/ folder is never read
or written), then asks every retrieval-benchmark question twice with caching
off and twice with it on, using the app's default search (hybrid + rerank).

Reports per pass: mean, p50 and p95 search time, Recall@5, cache hits, and
whether every result matches the uncached search exactly (same chunks, same
order). The second pass with caching on is the "repeated question" case.
Retrieval makes no Claude calls in any pass: questions are asked without
chat history, so the follow-up rewriter never runs.
"""

import argparse
import json
import statistics
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from evaluation.evaluation_runner import DATASET, RESULTS_DIR, _git_commit, _index_corpus, _isolate_storage
from evaluation.retrieval_metrics import percentile, recall_at_k
from rag import embeddings, retriever, settings


def _pass(questions: list[dict]) -> tuple[dict, list[list[str]]]:
    times, recalls, hits, order = [], [], 0, []
    for q in questions:
        start = time.perf_counter()
        results, info = retriever.retrieve_with_info(q["question"])
        times.append((time.perf_counter() - start) * 1000)
        recalls.append(recall_at_k(results, q["evidence"], 5))
        hits += info["cache"] == "hit"
        order.append([c["chunk_id"] for c in results])
    return {"mean_ms": round(statistics.mean(times), 1), "p50_ms": round(percentile(times, 50), 1),
            "p95_ms": round(percentile(times, 95), 1), "recall_at_5": round(statistics.mean(recalls), 4),
            "cache_hits": hits, "questions": len(questions)}, order


def _embedding_times(questions: list[dict]) -> dict:
    embeddings.query_cache.clear()
    out = {}
    for label in ("first", "repeat"):
        ms = []
        for q in questions:
            start = time.perf_counter()
            embeddings.embed_query(q["question"])
            ms.append((time.perf_counter() - start) * 1000)
        out[f"{label}_mean_ms"] = round(statistics.mean(ms), 2)
    return out


def run(corpus: int) -> dict:
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    questions = [q for q in data["questions"] if q.get("evidence")]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _isolate_storage(tmp / "store")
        _index_corpus(tmp / "pdfs", corpus)
        retriever.retrieve_with_info("warm up the models")

        settings.CACHE_ENABLED = False
        off_first, fresh = _pass(questions)
        off_repeat, _ = _pass(questions)

        settings.CACHE_ENABLED = True
        retriever.results_cache.clear()
        embeddings.query_cache.clear()
        on_first, first_order = _pass(questions)
        on_repeat, repeat_order = _pass(questions)
        memory = {c.name: c.stats() for c in (embeddings.query_cache, retriever.results_cache)}
        embedding = _embedding_times(questions)

    return {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "corpus_version": corpus,
        "search": {"mode": settings.SEARCH_MODE, "rerank": settings.RERANK_ENABLED,
                   "candidates": settings.RERANK_CANDIDATES, "final_k": settings.FINAL_K},
        "passes": {"cache_off_first": off_first, "cache_off_repeat": off_repeat,
                   "cache_on_first": on_first, "cache_on_repeat": on_repeat},
        "repeat_speedup": {
            "mean": round(1 - on_repeat["mean_ms"] / off_repeat["mean_ms"], 4),
            "p95": round(1 - on_repeat["p95_ms"] / off_repeat["p95_ms"], 4)},
        "cached_results_identical_to_uncached": first_order == fresh and repeat_order == fresh,
        "embedding_only": embedding,
        "cache_stats": memory,
        "claude_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the in-memory caches (free, no API calls).")
    parser.add_argument("--corpus", type=int, default=4, help="synthetic corpus version (default 4, as in CI)")
    parser.add_argument("--name", default="cache_benchmark", help="results file name, without .json")
    args = parser.parse_args()
    report = run(args.corpus)
    out = RESULTS_DIR / f"{args.name}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, p in report["passes"].items():
        print(f"{name:18} mean {p['mean_ms']:7.1f} ms  p50 {p['p50_ms']:7.1f}  p95 {p['p95_ms']:7.1f}  "
              f"Recall@5 {p['recall_at_5']:.4f}  hits {p['cache_hits']}/{p['questions']}")
    print(f"Repeated-question speed-up: mean {report['repeat_speedup']['mean']:.1%}, "
          f"p95 {report['repeat_speedup']['p95']:.1%}")
    print(f"Cached results identical to uncached: {report['cached_results_identical_to_uncached']}")
    print(f"Embedding only: {report['embedding_only']}")
    for s in report["cache_stats"].values():
        print(f"{s['name']}: {s['entries']} entries, ~{s['approx_bytes'] / 1024:.0f} KB")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()

# Fix: "fiscal year 2024" vs "FY2024"

## In one paragraph

The Phase 5 answer benchmark got 5 of 20 questions wrong, and every one was a search miss: the income-statement table never reached Claude. The cause was wording. Tables write **"FY2024"**, people type **"fiscal year 2024"**, and the reranker (a small model trained on web search) doesn't know they are the same. It preferred prose paragraphs that repeat "fiscal year 2024" even when they were about something else. The fix rewrites fiscal years in the question to the "FY2024" form **for searching only**. Claude still receives the question exactly as typed. **Answer correctness went from 75% to 100%.**

## How the cause was found

The same 5 questions, asked two ways, with today's search (hybrid + reranking):

| Question | Asked as "fiscal year 2024" | Asked as "FY2024" |
|---|---|---|
| F01 Northwind total revenue | evidence missed | found |
| F02 Cobalt Harbor operating income | missed | found |
| I01 Lumen Grid total revenue | missed | found |
| C01 Northwind operating income change | missed | found |
| C02 highest operating margin | missed | found |

## Options measured (search only, free)

Evidence reaching Claude = the evidence is among the 5 excerpts Claude receives (Recall@5).

| Option | Answer questions (15) | Retrieval questions, v3 (45) | Ranked 1st, v3 | Notes |
|---|---|---|---|---|
| No fix | 63% | 97.8% | 43/45 | |
| Add both spellings to the question | 66% | 96.7% | — | the prose still matched "fiscal year" |
| Score both spellings, keep the better | 91% | 97.8% | 43/45 | still misses C01 and C02; reranking takes twice as long |
| Normalize question *and* passages | 100% | 96.7% | ~40/45 | loses M05 entirely |
| **Rewrite the question to "FY2024" (chosen)** | **100%** | **97.8%** | 38/45 | free, no re-index |

### The cost of the chosen option
On 5 retrieval questions (D08, M03, Y02, Y04, Y05) the evidence moves from 1st place to 2nd (M03 to 4th). The reason is that their evidence is prose saying "fiscal year 2024", which now matches the question a little less. **None drop out of the 5 excerpts.** So at the default setting Claude gains the evidence for 6 questions and loses it for none.

| Corpus v3, hybrid + reranking | Before | After |
|---|---|---|
| Recall@5 | 0.978 | 0.978 |
| nDCG@5 | 0.965 | 0.918 |
| MRR@10 | 0.969 | 0.908 |

If you lower **Excerpts sent to Claude** below 5 in the sidebar, the lower rank can matter: with 1 excerpt, the first-place evidence count drops from 43 to 38 of 45.

Raw results: `evaluation/results/fiscal_year_rerank_v3.json` (before: `phase4_rerank.json`).

## Answer benchmark (calls Claude)

Same 20 questions as Phase 5, same answer code.

| Metric | Phase 5 | With this fix |
|---|---|---|
| Answer correctness | 75% (15/20) | **100% (20/20)** |
| Evidence reached Claude | 60% (9/15) | **100% (15/15)** |
| Faithfulness (judge) | 100% (20 claims) | 100% (32 claims) |
| Citations valid / supporting | 100% / 100% | 100% / 100% |
| Correct abstention | 100% | 100% |
| False abstention | 33% | **0%** |
| Answer check | 9 verified, 1 partial, 10 abstained | 13 verified, 2 partial, 5 abstained |
| Latency p50 / p95 | 1.96 s / 2.60 s | 2.93 s / 3.88 s |
| Answer cost per question | $0.0082 | $0.0085 |

- The 2 "partial" answers are C01 (+14.1) and C03 (+46). Both calculations are correct, but neither figure appears in any document, so the local number check flags them. The judge agrees they are right.
- Latency rose because 10 more questions now get a full answer instead of a quick "couldn't find".
- Cost of this run: $0.34. Raw results: `evaluation/results/fiscal_year_answers.json`.

## Limits
- With 20 questions, one question is 5 points. The jump from 75% to 100% is 5 questions, all traced to this one cause.
- Only fiscal years are handled ("fiscal year 2024", "fiscal 2024", "FY 2024", "FY24"). Other abbreviations that tables use (quarters like "Q3 2024", "YoY", "opex") could cause the same kind of miss. They are not in the benchmark, so they are not measured.
- The fix assumes documents write years like the test documents do ("FY2024"). A document that only ever says "fiscal year 2024" is still found by search, as the retrieval benchmark shows.

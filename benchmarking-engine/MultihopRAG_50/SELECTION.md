# The 50-question development set

**Purpose:** compare retrieval and context assembly repeatedly at manageable cost. Search all **609 articles** while running a fixed, coverage-oriented set of **50 questions**.

**The existing 50-question benchmark is corrected in place.** The cases come from upstream revision `71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82`, with reviewed question wording and evidence targets. Every active record still has exactly `query`, `answer`, `question_type`, and `evidence_list`. The corpus is unchanged. See [AUDIT.md](AUDIT.md) for the repair decisions and [data/repairs.json](data/repairs.json) for exact before/after records.

## 1. Primary coverage

| Question kind | 2 labelled articles | 3 labelled articles | 4 labelled articles | No labelled evidence | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Identify an entity: inference | 6 | 6 | 6 | — | 18 |
| Compare information | 6 | 6 | — | — | 12 |
| Compare across time | 6 | 6 | — | — | 12 |
| Insufficient information | — | — | — | 8 | 8 |
| **Total** | **18** | **18** | **6** | **8** | **50** |

Counts use **distinct article URLs**, not evidence-snippet counts. Q19, for example, has four facts from three original articles. One publisher can supply several distinct articles.

Six of the seven answerable groups contain two same-publisher and four cross-publisher cases. The three-article temporal group has one same-publisher and five cross-publisher cases; source quality took priority over that secondary quota. The repairs preserve these article sets and counts.

## 2. What the cases cover

- **Gathering:** recover conditions spread across two, three, or four articles, including several reports from one publisher.
- **Comparison and time:** compare quantities and source accounts; resolve actual publication ordering from metadata. The repaired temporal cases check report-specific content as well as original publication order, rather than vague changes of narrative.
- **Careful reading:** retain an opposite-wording pair and an order-reversal pair. Intentionally false clauses remain false when their answer is negative.
- **Source coverage:** include long articles and evidence late in articles, so returning document prefixes is insufficient.
- **Topic variety:** retain all six corpus categories. The 18 inference cases have distinct literal reference answers.
- **Abstention:** two cases each for missing named subjects, deriving answers from missing facts, related topics with insufficient detail, and familiar general-knowledge lures. These follow the source-only policy.

The 42 answerable cases contain **116 fact labels** and reference **89 articles from 23 publishers** within the full library. Their article sets are unchanged by the audit. Nineteen cases have a labelled fact whose first occurrence begins in the final quarter of an article; nine reference an article longer than **22,989 body characters**, the fixed corpus's nearest-rank 95th-percentile threshold. Science appears in three cases and health in two; cases can cover several categories.

The 42 answerable cases use **39 distinct labelled article sets**. Three repeats are intentional: original positions **630/1376** change comparison wording; **893/1630** reverse ordering; **560/1673** test different operations on shared FTX evidence. They are not counted as additional source-set coverage.

## 3. Selection and repair boundaries

Initial selection used labels, question wording, annotated facts, and nearby source context. It did not use model accuracy or retrieval scores to select favorable cases. The later audit repaired semantic defects while retaining the same cases and source sets; it did not remove cases because BM25 failed them.

Publication timestamps date the original article, not the first appearance of every fact in a rolling or updated body. Repaired temporal questions make that distinction explicit. Allegations, future plans, and conditional commentary retain the source's attribution and certainty.

**These are gathering targets, not proofs of indispensable reasoning depth.** One distinctive clue can reveal an entity, and one contradicted clause can establish a negative answer. Several articles may corroborate a result. The labels do not exhaust every valid alternative supporting passage.

Null cases have no labelled evidence. Targeted corpus and publisher checks support the labels under the source-only policy; they do not prove the absence of every possible semantic answer. A familiar answer from general knowledge does not supply the requested source evidence.

This is a **derived development benchmark**, not an official split or a representative estimate of the full benchmark. Rewrites can change difficulty even when type and article counts stay constant. Compare retrieval strategies using the same question and evidence files. The original 74% BM25 result predates these corrections; a fresh baseline is needed for the current questions.

## 4. Original public positions

These one-based positions identify the source cases before repair. They are provenance only. The runner reads the active records directly from its own local question file and does not resolve positions against another benchmark.

```text
1, 2, 11, 14, 16, 50, 69, 90, 136, 166, 188, 225, 245, 267, 279, 292, 313, 322, 323, 336, 386, 391, 399, 415, 499, 560, 579, 630, 688, 704, 893, 962, 1086, 1297, 1333, 1352, 1376, 1473, 1601, 1630, 1673, 1717, 1864, 2172, 2198, 2246, 2253, 2317, 2384, 2395
```

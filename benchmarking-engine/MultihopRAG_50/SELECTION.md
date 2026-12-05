# The 50-question development set

**Purpose:** compare retrieval and context assembly repeatedly at manageable cost. Keep all **609 articles** as the search collection; reduce only the questions.

**Definition:** `data/MultiHopRAG.json` contains the same 50 complete question records selected from dataset revision `71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82`. Each record retains the original `query`, `answer`, `question_type`, and `evidence_list` fields. The corpus is stored locally in `data/corpus.json`.

## 1. Primary coverage

| Question kind | 2 labelled articles | 3 labelled articles | 4 labelled articles | No labelled evidence | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Identify an entity: inference | 6 | 6 | 6 | — | 18 |
| Compare information | 6 | 6 | — | — | 12 |
| Compare across time | 6 | 6 | — | — | 12 |
| Insufficient information | — | — | — | 8 | 8 |
| **Total** | **18** | **18** | **6** | **8** | **50** |

Counts use **distinct article URLs**, not the number of evidence snippets. Six of the seven answerable groups contain two cases from one publisher and four across publishers. The three-article temporal group uses one same-publisher and five cross-publisher cases: clean evidence took priority over that secondary quota. One publisher can still mean several different articles.

## 2. What the secondary checks mean

- **Article disambiguation:** distinguish reports from the same publisher, not just publisher names.
- **Numerical comparison:** include quantity comparisons and comparisons between dated numerical reports.
- **Actual ordering:** include questions whose decisive publication dates must come from source metadata.
- **Careful wording:** retain an opposite-wording pair and an order-reversal pair, rather than treating every similar question as a duplicate.
- **Source reading:** include long articles and facts late in articles, so returning document prefixes is not sufficient coverage.
- **Topic variety:** include all six corpus categories, rather than mostly repeated Google/FTX stories. The inference component has 18 distinct literal reference answers.
- **Abstention:** two cases each for missing named subjects, deriving an answer from missing facts, related topics with insufficient detail, and familiar general-knowledge lures. Those lures deliberately test the source-only policy.

**Measured coverage:** the 42 answerable cases reference **89 articles from 23 publishers**, still searched among all 609 articles. Nineteen cases have a labelled fact whose first occurrence starts in the final quarter of an article; nine reference an article longer than 22,989 body characters, the full corpus's 95th-percentile threshold. Science appears in three cases and health in two. Cases can cover several categories.

The 42 answerable cases use 39 distinct labelled article sets. Three repeats are intentional: **630/1376** changes comparison wording; **893/1630** reverses time ordering; **560/1673** tests different operations on shared FTX evidence. These are counted as intentional repeats rather than new source coverage.

The original one-based question positions are recorded below for provenance only. The runner reads the complete records directly from its own question file; it does not resolve positions against another benchmark.

```text
1, 2, 11, 14, 16, 50, 69, 90, 136, 166, 188, 225, 245, 267, 279, 292, 313, 322, 323, 336, 386, 391, 399, 415, 499, 560, 579, 630, 688, 704, 893, 962, 1086, 1297, 1333, 1352, 1376, 1473, 1601, 1630, 1673, 1717, 1864, 2172, 2198, 2246, 2253, 2317, 2384, 2395
```

## 3. Selection method and limits

Selection used dataset labels, query wording, annotated facts, and nearby source context. It did **not** use model correctness, retrieval failures, or scores to choose favorable cases. All source facts for selected answerable cases were checked against their corresponding article bodies.

Review excluded candidates with suspect reference/evidence relationships. For example, Q1016 mixes a nominal publication date with subsequently updated article content, and alternative Q869 labels a bonus excerpt while its question needs line-adjustment evidence. Their removal is why publisher balance has one exception. The release files themselves were not repaired or relabelled.

This is a **coverage-oriented development set**. Its aggregate result must not be presented as an unchanged official full-benchmark result or as a statistically representative estimate.

**Labelled source count is not proven reasoning depth.** Some negative comparisons can be refuted by a single contradicted clause, and some extra articles corroborate rather than independently determine an answer. Per-case notes preserve those limits. We have not established that every labelled source is indispensable.

Null questions have no labelled evidence. Their review uses targeted corpus checks and the release labels, not an exhaustive semantic proof of absence. Several could be answered from outside knowledge; under our source-only policy, that is not sufficient support.

The original corpus, questions, reference answers, and evidence labels remain unchanged. No scoring or embedding generation was added while creating this selection.

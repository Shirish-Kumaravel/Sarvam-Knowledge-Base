# BM25 + mLateOn + local reranker

Test reranking over the current hybrid's short passages. The earlier completed
reranker used BM25 + Qwen dense candidates. This is a separate method and leaves
all existing methods, indexes, saved results and the workflow default unchanged.

```text
BM25 top 100 + body-only mLateOn top 100
                      ↓
Existing 2:1 rank fusion, constant 10
                      ↓
Top 100 unique short passages, before the article cap
                      ↓
Existing local Qwen3-Reranker-0.6B
                      ↓
16 original passages, maximum six per article
                      ↓
Unchanged answering model, prompt and scoring
```

## Why test this combination?

The saved hybrid's top hundred candidates contain **97.62% of labelled sources
and 92.46% of labelled facts**, versus **92.06% / 77.18%** in its selected sixteen
passages. These are availability diagnostics, not predicted achievable scores.
Reranking tests whether local relevance scoring retains more useful evidence.

## Fixed settings and responsibilities

- Reuse existing BM25 and body-only mLateOn representations, with **128-word
  passages and 32-word overlap**. No re-ingestion, document encoding or new index.
- Keep both raw hundred-hit lists, **2:1 weights / constant ten**, and take the
  best hundred unique ranges without an intermediate six-per-article cap.
- Reuse the downloaded Qwen3-Reranker-0.6B, its standard instruction, full
  body-only passage inputs and original numerical scorer. No metadata prefix,
  new model, question planner, source summaries or follow-up retrieval.
- Apply the existing sixteen-result/six-per-article selection after reranking.
  Equal reranker scores retain incoming hybrid rank. Preserve exact source text,
  arbitrary metadata, source fingerprints and character locations.
- `prepare()` validates existing indexes and loads the reranker. Missing or
  incompatible representations are refused instead of silently rebuilt.
- `get_candidates()` constructs and materializes the uncapped shortlist.
  `retrieve()` scores it and calls the shared final selector.

The candidate body volume is approximately the same as the earlier short-
passage reranker, substantially smaller than reranking whole hierarchy sections.
Runtime must still be measured. Retrieval time includes local question encoding,
candidate discovery, reranking and final selection; model loading is preparation.

The authorized benchmark will use the existing 609-article instance and all fifty
questions. Candidate and selected coverage will be calculated from the saved
live contexts, with no second retrieval pass. Compare with saved BM25, Qwen
hybrid, previous reranker, current hybrid and planned-search results; no baseline
rerun or rescoring. The same answering provider settings and scorer are retained.

## Completed fifty-question result

| Measurement | Saved BM25 + mLateOn | Saved Qwen hybrid + reranker | New mLateOn hybrid + reranker |
| --- | ---: | ---: | ---: |
| Correct answers | 43/50 (86%) | 45/50 (90%) | **45/50 (90%)** |
| Source coverage | 92.06% | 91.67% | **92.26%** |
| Labelled-fact coverage | 77.18% | 84.33% | **84.33%** |
| Mean retrieval | 0.413 s | 11.574 s | **11.720 s** |
| Mean answering input | 6,947.96 tokens | 6,922.98 tokens | 6,928.32 tokens |

The new method gains Q26/Q45/Q49 and loses Q5 against the selected hybrid.
Against the earlier reranker it has identical answer correctness and fact
coverage on every question. Only Q22's source coverage improves. The selected
sets differ on 32/50 questions, so this is not an accidental replay of old
contexts; the changed passages simply do not improve these measured outcomes.

The run has zero malformed answers or judge errors and 100% citation integrity
under the existing pointer-validity definition. Coverage averages 42 answerable
questions; accuracy includes eight insufficient-information cases. This is one
development-set trial, not a general claim about encoder quality or complete
claim grounding. Timings are separate-run measurements and include trace and
power-check overhead; the new internal retrieval timer alone averages 11.659 s.

All 32 focused tests passed. The audit reproduced every candidate/selection and
verified 5,000 candidates plus 800 returned original passages. Existing indexes,
shared code and five reference runs stayed unchanged. The workflow default
remains the fast BM25 + mLateOn hybrid.

[Full report](../../../../data/benchmark_runs/MultihopRAG_50-20261206T190521708841Z-1063fea3/report.md) ·
[Saved-reference comparison](../../../../data/benchmark_runs/MultihopRAG_50-20261206T190521708841Z-1063fea3/comparison.md).

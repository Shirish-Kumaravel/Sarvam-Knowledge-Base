# Hierarchy + local reranker

Test whether the existing local Qwen reranker can retain more of the evidence
already available in the hierarchy's candidate collection. This is a separate
retrieval method; it does not change the selected default or previous methods.

```text
Existing hierarchy + body-only mLateOn question search
                       ↓
Complete union: up to 100 lexical + 100 semantic parent sections
                       ↓
Qwen3-Reranker-0.6B scores each whole section against the question
                       ↓
Choose six articles by their best reranked section
                       ↓
Best section per article, then additional reranked sections
                       ↓
Maximum five sections/article, whole-request input allowance
                       ↓
Original text + citation locations → unchanged answerer and scorer
```

## Why this test

The saved hierarchy candidate diagnostic contained 98.81% of labelled facts,
while its selected context contained 79.37%. This is evidence of room to improve
selection. It is not a prediction that a reranker can achieve 98.81% within a
small context: the candidates contain far more text than the final allowance.

The previous article nomination gate could discard a needed source before
evidence selection. This variant removes that gate, scores the full candidate
union, and chooses articles from the reranked sections. Article allocation and
ranking therefore change together. The question is unchanged; no planner or
question-specific parsing rules are added.

## Reuse and fixed settings

- Require the completed model-free hierarchy and body-only mLateOn vectors;
  missing or stale representations are refused. No rebuilding, ingestion,
  generated summaries, new document embeddings or planning API calls.
- Preserve lexical/semantic section discovery: 100 distinct parents each,
  2:1 RRF with constant 10. Score every unique parent, not only a top-100 subset.
- Use the existing local Qwen3-Reranker-0.6B, its standard instruction and full
  original section bodies. No metadata prefix or scoring-window truncation.
  The scorer explicitly rejects a full input exceeding its 32,768-token window.
- Keep existing canonical sections: target 512 words, ceiling 768. Scores rank
  sections, not whole answers; complementary evidence can still be lost.
- Stable score ties retain discovery rank. Choose up to six articles, then the
  existing best-per-article/global-fill selector with up to five sections each.
  Whole sections that cannot fit are skipped; no text is shortened.
- The default allowance is 11,000 local tokenizer proxy tokens for the complete
  answering request. The benchmark uses the prior hierarchy's saved per-question
  upper bounds. Actual API tokens remain the authoritative cost measurement.

## Code and measurements

`__init__.py` contains the small adapter: preparation, candidate materialization,
reranker-based allocation and the common `retrieve(question, instance_path)` API.
It reuses existing discovery, numerical reranking and source-selection modules.

Retrieval time includes local question encoding, candidate discovery, full
reranking and final selection. No API planning time is involved. The experiment
records candidate and selected source/fact coverage separately, actual answering
input tokens, and answer accuracy. Baselines are read from saved runs.

Scoring full sections is substantially more work than the earlier 100-short-
passage reranker. The saved union has 127–180 sections/question, averaging 498
words each. Preserve that full pool to test the hypothesis; measure its latency
rather than assuming the previous reranker's runtime carries over.

## Experiment stopped for latency

The user stopped the first run after eleven saved responses, during question
twelve. The first retrieval took 172.97 seconds; the next ten averaged **52.33
seconds**. This full-section configuration is too slow for the intended use.
No judge calls were made, so there is no answer-accuracy result. Partial records
are preserved, the default is unchanged, and no replacement run was started.

[Interrupted report](../../../../data/benchmark_runs/MultihopRAG_50-20261206T182325186086Z-7f456476/report.md).

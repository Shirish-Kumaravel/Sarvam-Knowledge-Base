# Hybrid retrieval followed by local passage reranking

This separate method adds a content-based choice between hybrid retrieval and
the existing answering workflow. The accepted hybrid baseline remains intact.

```text
BM25 top 100 + dense top 100
              ↓
Current RRF: BM25:dense 2:1, constant 10
              ↓
Top 50 distinct passages, before the article cap
              ↓
Local Qwen reranker reads each question + passage body
              ↓
Best 16 passages, maximum six per article
              ↓
Unchanged answering workflow
```

## What changes?

The separate **Qwen3-Reranker-0.6B** model scores the actual question and passage
together. Sort those scores from highest to lowest, using original RRF order to
resolve ties. Apply the article cap only after reranking, preserving candidates
that may contain useful evidence deep within one article.

The first experiment uses the model's official retrieval instruction:

> Given a web search query, retrieve relevant passages that answer the query

Only source bodies are scored. Existing metadata and exact source locations travel
with each passage and are returned unchanged; they do not enrich the ranking input.

## Why 50 candidates?

Fifty is a starting local-compute budget, not an established optimum. A read-only
audit found **86.11% labelled-fact availability** in the top-50 candidate pool,
compared with **75.00% coverage** in the baseline's final 16. That demonstrates
headroom, not a promise that reranking can retain all of it within the final limits.
Some missing facts appear only beyond 50; evidence absent from the candidate pool
cannot be recovered by reranking.

A local pilot scored 50 real candidate pairs in **5.23 seconds**. This is one
timing observation, not a guarantee for the full benchmark or every question.

## API and storage

- `prepare(instance_path)` reuses the baseline's read-only index validation and
  records the separate reranker model identity. No source ingestion or corpus
  embedding build occurs.
- `retrieve(question, instance_path)` returns the standard `{text, metadata}`
  passage list. The answerer receives only the final 16, not all candidates.
- `get_candidates(question, instance_path, limit=50)` reads the prepared indexes
  and constructs the uncapped hybrid shortlist.
- `select_passages(candidates, scores, top_k=16, max_passages_per_article=6)` applies
  stable score ranking and final limits without mutating the passage records.
- Existing body-only 128-word passages, 32-word overlap, embedding model, both
  indexes, component candidate depth and RRF settings remain unchanged.
- No extra paid model request, question rewriting, follow-up search, new index or
  change to the selected workflow default is added. Retrieval timing includes
  local reranking; model loading remains initial preparation.

Each passage is scored independently. High individual relevance does not guarantee
that the final set covers every condition or combines all needed documents.

[Official model and scoring examples](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B).

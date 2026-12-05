# BM25 + body-only dense search with Reciprocal Rank Fusion

This method combines the existing 128-word BM25 and Qwen dense indexes. It does
not change the question, rebuild passage embeddings, or modify either baseline.

```text
                  ┌─ BM25: top 100 raw passages ────┐
Question ─────────┤                                 ├─ RRF → 16 passages → answering
                  └─ Dense: top 100 raw passages ───┘          maximum 6/article
```

## The fixed experiment

- Same body-only 128-word passages, 32-word overlap, source metadata and exact
  character locations as both component indexes.
- Retrieve up to 100 candidates from each method **before** imposing an article
  cap. BM25 uses its existing safe OR-word expression; dense uses the unchanged
  full question and original Qwen query instruction.
- Identify the same passage by internal document ID + start/end character range.
  These internal keys do not enter model-facing passages.
- Give each ranking equal weight. A passage receives `1 / (60 + rank)` from each
  list containing it, with ranks beginning at one. A passage appearing in both
  lists receives both contributions. Duplicate entries within one list count once.
- Sort by fused score; ties use best component rank, then document/range order.
  Select up to 16 passages with no more than six from one article.
- Send only the original exact body slices and their existing source/location
  metadata to the unchanged answering workflow. Candidate scores are not prompts.

The candidate depth of 100 and RRF constant 60 are conventional starting choices,
not measured optima for our corpus. Keeping the final passage allowance unchanged
lets us compare the information selected without simply sending more passages.

## API and storage

- `prepare(instance_path)` validates both existing indexes against the current
  source corpus, component settings, model identity and shared passage locations.
  A missing or incompatible index raises an error; this method never builds one.
- `retrieve(question, instance_path)` returns the standard list of
  `{text, metadata}` passages.
- Reuses `retrieval/bm25_capped_128/index.sqlite3` and
  `retrieval/dense_qwen/index.npz` in place. No hybrid index directory is created.
- Loading both indexes and the local Qwen encoder is preparation. Timed retrieval
  includes the question embedding, both searches, fusion and passage assembly.

There is no extra model API call, question decomposition, reranking model or
answer-dependent follow-up. The baseline workflow selection is unchanged.

[Original RRF paper](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf).

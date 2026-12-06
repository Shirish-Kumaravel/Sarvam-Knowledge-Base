# Body-only mLateOn late interaction

This is a separate retrieval experiment. It changes passage matching while
keeping the current 128-word passages, 32-word overlap, final 16 passages and
maximum six passages per article.

```text
Stored bodies → exact passage windows → mLateOn token vectors (prepared once)
Complete question → mLateOn token vectors → MaxSim over every indexed passage
                  → rank → final 16 / article cap six → existing answerer
```

- `prepare(instance_path)` builds or reuses this method's own representation.
- `retrieve(question, instance_path)` returns exact source text and the existing
  source metadata / character-location citation format.
- `encoder.py` owns the verified local model, full-input checks, neural encoding
  and batched MaxSim. `__init__.py` owns windows, storage, reuse and selection.
- Only original body text is encoded. Publisher, title and date are passed
  through to the answerer but do not contribute to retrieval scores.
- Model: `lightonai/mLateOn`, supplied locally in ignored `data/models/mLateOn/`.
  The asset manifest records the exact supplier commit and file fingerprints.
- Runtime: Apple MPS, float16, SDPA; 128-dimensional normalized token vectors.
  Saved `[Q]` / `[D]` markers are preserved, query expansion stays disabled,
  and complete questions/passages are checked before encoding.
- There is no BM25 filtering, Qwen embedding, hybrid fusion, neural reranker,
  score threshold, metadata rule or follow-up search.

The index lives in
`data/instances/<instance-id>/retrieval/late_interaction_mlateon/index.npz`.
It stores a flattened float16 token matrix and offsets identifying each
variable-length passage, plus document IDs, original character ranges and
source/model/settings identity. Passage views share that matrix: matching does
not create a padded copy of the full collection. GPU matching is chunked by
the encoder to bound intermediate memory. Score ties retain source-ID and
passage-position order; the article cap is applied after ranking all passages.

Publication is atomic, and changed source content, encoder identity or settings
invalidates reuse. Index validation checks dimensions, ragged offsets and
finite normalized values. Existing source records and other methods' indexes
are untouched. Preparation is outside benchmark question timing; retrieval
includes query encoding, exact matching, ranking and source-passage assembly.

The local feasibility pilot establishes compatibility and numerical correctness,
not retrieval quality. The new benchmark must establish evidence coverage,
answer accuracy, input-token use and actual retrieval latency. Compare against
saved reference runs without regenerating their answers or scores.

References: [mLateOn](https://huggingface.co/lightonai/mLateOn),
[ColBERT](https://arxiv.org/abs/2004.12832).

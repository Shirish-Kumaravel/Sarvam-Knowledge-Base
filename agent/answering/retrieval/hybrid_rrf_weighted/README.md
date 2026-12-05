# BM25 + dense search with weighted RRF

This experiment gives BM25 twice the influence of dense search. All other
settings and the existing component indexes stay unchanged.

```text
                  ┌─ BM25: top 100 ── weight 2 ─┐
Question ─────────┤                            ├─ weighted RRF → up to 16 passages
                  └─ Dense: top 100 ─ weight 1 ─┘                  maximum six/article
```

## What changes?

For each passage, add:

```text
2 / (60 + BM25 rank) + 1 / (60 + dense rank)
```

- Ranks begin at one. A missing passage receives zero from that search.
- The same document ID and character range identify the same passage.
- A duplicate within one list contributes only at its first original rank.
- Ties use the best component rank, then document ID and character range, as in
  the equal-weight method.
- Twice the weight does not reserve twice as many final slots for BM25.

**Hypothesis:** greater BM25 influence may preserve high-ranked lexical clues that
equal-weight fusion discarded. The fixed 2:1 ratio is a starting experiment, not
an established optimum or a guarantee of better results.

## What stays fixed?

- RRF constant **60** and **100 raw candidates per method**, before the article cap.
- Up to **16 final passages**, maximum **six per article**.
- Body-only **128-word passages**, with **32-word overlap**.
- Original full question, Qwen query instruction, model, vectors and exact cosine search.
- BM25 matching/tokenization, source metadata and exact citation locations.
- Existing answering prompt and benchmark scorer.

## API and storage

- `prepare(instance_path)` reuses `hybrid_rrf`'s read-only source/index/model and
  passage-alignment validation, then records the weighted experiment's identity.
- `retrieve(question, instance_path)` returns the same `{text, metadata}` list
  consumed by the answering workflow.
- Reuses the existing `bm25_capped_128/index.sqlite3` and `dense_qwen/index.npz`.
  Missing or stale indexes fail rather than rebuild. No weighted index directory
  or duplicate passage vectors are created.
- The original equal-weight method, component methods, their settings and the
  workflow's selected default are not modified.

This method adds no question-generation model call, reranking model or follow-up
search. Retrieval time still includes question encoding, both searches, fusion
and passage assembly; initial preparation is measured separately.

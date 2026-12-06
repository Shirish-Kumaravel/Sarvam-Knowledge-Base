# BM25 + body-only mLateOn

**This is the retained fast baseline and the search component used by the final
[planned hybrid](../planned_hybrid/README.md).** The final workflow adds one
configured-LLM planning call before these searches.
It combines body-only word search with mLateOn token-level matching, using the
fixed fusion settings and context allowance below. Earlier methods and saved
results remain available as comparisons.

```text
BM25 raw top 100 ────────┐
                        ├─ weighted RRF, BM25:mLateOn = 2:1, constant 10
mLateOn raw top 100 ─────┘
                           → top 16, maximum six per article
                           → unchanged answerer and scorer
```

- `prepare(instance_path)` validates and reuses the completed
  `bm25_capped_128/index.sqlite3` and `late_interaction_mlateon/index.npz`
  beneath the existing instance's `retrieval/` directory.
- Preparation refuses missing, stale or misaligned indexes. It creates no new
  representation and never calls either component's index builder.
- The default answering workflow owns component preparation: it builds or
  refreshes the BM25 and mLateOn representations when needed, then calls this
  strict hybrid validator. Existing compatible representations are reused.
  New or changed sources can therefore require local embedding preparation;
  the hybrid method itself remains read-only.
- `_rank_bm25` uses the existing body-only query/tokenisation policy.
  `_rank_mlateon` encodes the complete question once and scores all stored
  passage vectors by exact MaxSim. Each contributes its uncapped top 100.
- `fuse_rankings` combines ranks rather than incompatible raw scores; article
  caps apply only after fusion. The 2:1 weights and constant 10 are inherited
  controls, not established optimal values for mLateOn.
- `retrieve(question, instance_path)` returns the same exact text, original
  metadata and character-location objects as other methods. Passage windows
  remain 128 words with 32 words of overlap. Metadata is not encoded or scored.
- There is no Qwen model execution, cross-encoder reranker, query rewriting,
  publisher parser, follow-up search, extra dependency or runtime option.
  The ordinary workflow now selects this method.

The reference is the unchanged saved run
`MultihopRAG_50-20261206T114014464802Z-c516eb33`: **43/50 correct (86%)**,
**92.06% source coverage**, **77.18% labelled-fact coverage**, **0.413 seconds**
mean retrieval and **6,947.96** mean answering input tokens.
[Saved report](../../../../data/benchmark_runs/MultihopRAG_50-20261206T114014464802Z-c516eb33/report.md).

Future hierarchical and graph experiments will add evidence alongside these
baseline sixteen passages, with their own declared token allowance. They will
not replace or shrink this baseline context. Compare structural additions with
a flat-hybrid expansion at the same larger token budget, and record preparation,
retrieval and any extra model costs separately. These additions are planned,
not implemented. New methods should be compared with saved results without
regenerating their answers or grading decisions.

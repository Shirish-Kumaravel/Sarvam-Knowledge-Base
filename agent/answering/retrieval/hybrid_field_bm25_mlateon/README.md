# Field-aware BM25 + body-only mLateOn

This separate experiment makes title and publisher searchable while preserving
the existing BM25 + mLateOn fusion, passage boundaries and answering interface.

```text
Existing passage bodies + original title/publisher → field-aware BM25 top 100 ─┐
Existing body-only mLateOn token vectors → unchanged mLateOn top 100 ─────────┘
                                → RRF 2:1 / constant 10
                                → final 16 / maximum six per article
                                → unchanged answering workflow
```

- `prepare(instance_path)` validates both required existing indexes and builds
  only this method's additional SQLite word index. `retrieve(question,
  instance_path)` returns the standard `{text, metadata}` passages.
- `__init__.py` owns field-index preparation, field-aware word matching and
  fusion orchestration. Existing code owns the reused neural ranking and RRF.
- `body` is the exact original passage. `title` comes from original metadata
  `title`; `publisher` comes from original metadata `source`. Missing/non-string
  values are indexed as blank, without inventing values or changing metadata.
- The full question searches all three fields with the existing OR query
  expression and Porter/Unicode61 tokenizer. There are no publisher aliases,
  clause patterns, source filters, date interpretation or per-question rules.

The fixed global field weights are **body 1, title 2, publisher 2**. These are
moderate engineering priors: a title/publisher hit counts twice a body hit in
SQLite's weighted term-frequency calculation. They are not known optima, and
are fixed before the coverage check. This is SQLite FTS5 column-weighted BM25,
not a claim to implement canonical BM25F with per-field length normalisation.
Adding fields also changes indexed lengths and term statistics; the experiment
tests that complete word-search representation, not field boosts in isolation.

The new index is
`data/instances/<instance-id>/retrieval/hybrid_field_bm25_mlateon/index.sqlite3`.
It copies the exact existing 128-word/32-overlap passage coordinates, adds the
article fields, and is published atomically. Source records and other indexes
are not rewritten. mLateOn embeddings remain **body only** and are never rebuilt
by this method. Missing/stale required representations fail explicitly.

Final ranking still uses BM25:mLateOn weights 2:1, RRF constant 10, uncapped raw
top 100 per branch, final 16 and cap six. Metadata and character locations in
returned passages remain exact originals, including fields not searched here.
Ordinary workflow defaults are unchanged.

Compare coverage with the saved body-only hybrid before running answering.
Retain the field weights and other controls regardless of whether that check
passes; a weak result is not permission to tune against the same questions.

Reference: [SQLite FTS5 BM25 column weights](https://www.sqlite.org/fts5.html#the_bm25_function).

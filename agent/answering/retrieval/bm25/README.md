# BM25 baseline

This method finds passages by matching question words against article body text.
It uses SQLite FTS5's built-in BM25 ranking and needs no model or external service.

```text
Stored sources → prepare overlapping passages → saved FTS5 index
Question → rank matching passages → top 8 exact source slices → answering
```

BM25 scores each passage as one searchable unit. Its term-frequency and length
statistics therefore describe passages, not whole original articles. Several
overlapping passages from the same article can occupy separate result slots.

## Declared settings

| Choice | Baseline value | Reason |
| --- | --- | --- |
| Searchable text | Body only | Keep the initial matching rule simple; metadata remains available to the answer model. |
| Passage size | 256 whitespace-separated words | Give a focused evidence region with surrounding explanation. |
| Passage overlap | 32 words | Reduce the chance that a sentence or fact is split at a window boundary. |
| Returned passages | Up to 8 | Bound answer context while allowing evidence from several articles. |
| Ranking | FTS5 BM25; `k1=1.2`, `b=0.75` | Record the engine's fixed constants; these are not adjustable through this implementation. |
| Tokenizer | `porter unicode61 remove_diacritics 2` | Match English word stems and normalize case/diacritics. |
| Question matching | OR across every distinct question word | A passage may supply just one part of a multi-source answer. No 64-word cutoff. |
| Equal scores | Passage insertion order | Keep tied results reproducible. |

**These are starting heuristics, not proven best settings.** A whitespace word is
not a model token. The question tokenizer and FTS5 tokenizer also split words
differently from the simple window counter. No reranking, source-diversity cap,
query expansion, dense embeddings, or follow-up search is included.

## Preparation and source locations

- `prepare(instance_path)` builds or reuses
  `<instance>/retrieval/bm25/index.sqlite3`. Its result records the method,
  settings, source fingerprint, document/passage counts, SQLite version,
  preparation time, and whether the index was reused.
- The benchmark calls preparation before timed questions through the agent's
  public API. `retrieve(question, instance_path)` also checks preparation so
  direct CLI questions remain correct after new ingestion.
- A changed source collection or representation setting triggers rebuilding.
  Repeated ingestion of identical records only changes batch history, so the
  index can be reused. The completed replacement is published atomically.
- Preparation reads source storage without editing source records. Every
  nonblank body is covered through its final word, including long articles.
  Empty and whitespace-only bodies have no searchable passages.
- Returned text is an exact slice of the original body. `make_passage` attaches
  the complete original metadata, the hash of the original metadata plus body,
  and zero-based character offsets: start inclusive, end exclusive. Derived
  locations do not change source identity or create ingested documents.

FTS5 returns smaller, negative BM25 scores for stronger matches; the retriever
therefore sorts ascending. See the [official BM25 documentation](https://www.sqlite.org/fts5.html#the_bm25_function).

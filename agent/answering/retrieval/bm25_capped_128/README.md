# Capped BM25 with 128-word passages

This separate method uses **128 whitespace-separated words per passage**, with
**32 words of overlap**, **up to 16 results**, and **at most six passages from
one original article**. All other matching and selection choices are unchanged
from `bm25_capped`.

```text
Stored article bodies → 128-word windows, 32-word overlap → separate FTS5 index
Question → unchanged BM25 ranking → sixteen results, maximum six/article
```

`prepare(instance_path)` stores or reuses
`<instance>/retrieval/bm25_capped_128/index.sqlite3`. It never replaces the
baseline's 256-word index. Original documents, ingestion batches and metadata
are unchanged; every returned passage retains exact original character offsets.

`retrieve(question, instance_path)` uses the same query normalization and capped
selection step as the 256-word variant. It scans ranked matches until sixteen
eligible passages are selected or matching results are exhausted. Articles are
stored source records, not publishers. There are no extra model calls.

The overlap stays at 32 words deliberately, so it is now 25% of a full passage.
This is a separate passage-size experiment, not a claim that 128 words is better.
Compare evidence recovery, answer accuracy and actual answering input tokens.

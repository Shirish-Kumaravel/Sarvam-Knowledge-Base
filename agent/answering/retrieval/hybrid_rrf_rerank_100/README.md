# Rerank one hundred hybrid candidates

This separate experiment changes **only the reranking shortlist from 50 to 100**.
It preserves the 50-candidate method for comparison and reuses its model and helpers.

```text
BM25 top 100 + dense top 100
              ↓
Existing RRF: weights 2:1, constant 10
              ↓
Top 100 distinct candidates, before the article cap
              ↓
Same local Qwen reranker, same body-only instruction
              ↓
Final 16 passages, maximum six per article
```

## Why expand the shortlist?

A read-only audit using cached question vectors found that some labelled evidence
is outside the first 50 but inside the first 100 fused candidates:

| Candidate availability, 42 answerable questions | Top 50 | Top 100 |
| --- | --- | --- |
| Source coverage | 95.63% | 96.43% |
| Labelled-fact coverage | 86.11% | 92.66% |
| Questions with all labelled facts available | 29/42 | 35/42 |

Q23, Q45 and Q49 have all labelled facts available only in the larger shortlist;
Q26 also gains labelled evidence. These measurements describe **candidate
availability**, not final reranker performance. One hundred candidates do not
guarantee that all necessary evidence survives selection into sixteen passages.

## What remains fixed?

- Existing BM25 and dense indexes and their raw **100 candidates each**.
- RRF weights **2:1**, constant **10**, deduplication and deterministic ordering.
- Qwen3-Reranker-0.6B, official instruction and body-only scoring input.
- Source bodies, metadata, citation locations, 128-word passages and 32-word overlap.
- Final **16 passages / six per article**, answering prompt, model settings and scorer.

The larger shortlist requires **5,000 question/passage evaluations** over fifty
questions rather than 2,500. This doubles the pair count, not necessarily the
whole benchmark runtime; additional latency must be measured.

## API and storage

- `prepare(instance_path)` reuses the existing validation/model preparation and
  records this method's identity without mutating the original record.
- `retrieve(question, instance_path)` reuses candidate construction, local scoring
  and final selection from the 50-candidate method.
- No corpus ingestion, passage re-embedding, new index, new paid retrieval API,
  change to an earlier method or switch of the selected workflow default is added.

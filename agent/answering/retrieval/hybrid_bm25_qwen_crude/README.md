# Untuned original-settings BM25 + Qwen reference

This separate comparison restores the settings explicitly selected by the user.
It leaves Cisco-planned retrieval as the application default.

```text
Original question
  ├─ BM25: 100 body-only passage candidates
  └─ Qwen3-Embedding-0.6B: 100 body-only passage candidates
       → equal-weight RRF, constant 60
       → top eight passages, without an article cap
       → unchanged source-grounded answering workflow
```

| Choice | Value |
| --- | --- |
| Passages / overlap | 256 / 32 whitespace-separated words |
| Word search | Original SQLite FTS5 BM25, OR query, body only |
| Dense search | Local Qwen3-Embedding-0.6B, official query instruction, exact cosine |
| Candidate depth | 100 per branch, before fusion |
| Fusion | One equal vote `1 / (60 + rank)` per branch per exact passage |
| Final allowance | Eight passages; no per-article restriction |
| Excluded | Planning, metadata ranking, reranking, expansion, follow-up search |

`prepare(instance_path)` reuses the original `retrieval/bm25/index.sqlite3`
and builds/reuses `retrieval/dense_qwen_256/index.npz`. The existing 128-word
Qwen vectors remain separate and unchanged. `retrieve(question, instance_path)`
only reads compatible prepared representations and encodes the question.

This is an explicitly defined untuned reference, not a universal hybrid default
or a verbatim historical run. The answering model, prompt, source corpus,
questions and scorer stay fixed. Eight × 256 and sixteen × 128 both allow about
2,048 body words, but actual input tokens differ with text, metadata and wrappers.
Preparation time is recorded separately from question retrieval latency.

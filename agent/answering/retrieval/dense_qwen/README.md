# Independent Qwen dense retrieval

`prepare(instance_path)` builds/reuses the local passage vectors.
`retrieve(question, instance_path)` returns the usual exact text + source/location metadata.

```
Stored bodies → 128-word passages, 32-word overlap → local Qwen embeddings
Question → instructed Qwen embedding → exact cosine ranking over all passages
         → top 16, maximum six per article → answering workflow
```

- Model: Qwen3-Embedding-0.6B, revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`.
- Runtime: Sentence Transformers / PyTorch, Apple MPS GPU, FP16 model weights.
- Representation: full 1,024-dimensional, normalized float32 passage vectors.
- Only body text is embedded; source metadata is preserved in returned passages.
- Official query instruction applies only to questions. Saved model modules use last-token pooling.
- Full passage/question token counts are checked against 32,768; oversized inputs fail without silent truncation.
- No word-search filtering, hybrid ranking, reranker, threshold or follow-up search.
- One instance's index is `data/instances/<id>/retrieval/dense_qwen/index.npz`.
  It stores vectors, internal document IDs, character offsets, and source/model/settings identity.
- Completed indexes are published atomically. Source/model/settings changes invalidate reuse.
- Passage preparation occurs before benchmark question timing. Each question's retrieval time includes
  query embedding, exact similarity ranking and passage assembly, with the model kept resident.

`encoder.py` owns local model loading/encoding. `__init__.py` owns chunking, index preparation and ranking.
BM25 remains in its own folders. Choose a method through the import in `agent/answering/workflow.py`.

Install this folder's `requirements.txt` into the project virtual environment. Place the pinned model
files and their `asset-manifest.json` in `data/models/Qwen3-Embedding-0.6B/` (ignored by Git).
The implementation loads local files only and verifies their hashes; it never downloads weights.

These are starting settings, not proven dense optima. They initially match the working BM25
passage/selection settings so the comparison changes matching rather than context allowance.

References: [Qwen model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B),
[Sentence Transformers execution options](https://www.sbert.net/docs/sentence_transformer/usage/efficiency.html).

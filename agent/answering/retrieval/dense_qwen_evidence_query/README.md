# Qwen dense retrieval with an evidence-oriented question instruction

This experiment changes only how the full question is embedded. It uses the
original body-only passage vectors, source locations and ranking policy.

```text
Same full question + alternative instruction → Qwen question vector
                                            → existing body-only passage vectors
                                            → top 16, maximum six per article
```

The fixed instruction is:

> Given a multi-part question, retrieve passages that help verify or refute one or more of its factual conditions.

- `prepare(instance_path)` delegates passage preparation to `dense_qwen` and records
  the separate question policy. Existing compatible vectors are reused in place;
  this method creates no duplicate passage index.
- `retrieve(question, instance_path)` returns the same exact body text + source/location
  metadata structure as other methods. Passage size remains 128 words with 32-word overlap.
- The model, pooling, 1,024 dimensions, float32 normalization, cosine ranking and article
  cap remain unchanged. All body-only `dense_qwen` settings and files remain intact.
- The explicit query prompt applies to one encoding call. It does not mutate the shared
  model's saved prompts or pretend that the passage encoder used the new instruction.
- The full question is preserved; inputs are length-checked and never silently truncated.
- No question splitting, follow-up search, reranking, metadata prefix or word search is added.
- The existing answering prompt is unchanged. This instruction is for the embedding model.

Hypothesis: task-specific question encoding may better match passages establishing individual
conditions. One vector still combines all clues, so this is a bounded experiment, not a
guarantee of complete evidence gathering. The baseline workflow remains selected until review.

[Qwen's instruction interface](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B).

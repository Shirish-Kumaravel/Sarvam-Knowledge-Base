# Qwen dense retrieval with article metadata

This independent method tests whether article identity helps find the correct evidence.

For each original 128-word body passage, Qwen embeds:

```text
Title: <original title>
Publisher: <original source>
Published: <original published_at>

<original body passage>
```

- The original `source` field supplies the publisher; `published_at` is preserved verbatim.
- The body still uses 128-word windows and 32-word overlap. The prefix is additional encoding input.
- The same local Qwen model, query instruction, 1,024 dimensions and exact cosine ranking are used.
- Return the top 16 passages, with at most six per article. No word-search/hybrid component.
- Returned passage text contains only the exact source-body slice. Full original metadata and
  character locations are preserved, so prefixes cannot artificially satisfy fact-coverage checks.
- The independent index lives in `<instance>/retrieval/dense_qwen_metadata/index.npz`.
  Source/model/settings identity includes the exact prefix template; body-only indexes remain intact.
- `prepare(instance_path)` and `retrieve(question, instance_path)` use the same API as other methods.
  Index storage/ranking and the local encoder are shared with `dense_qwen`; this folder owns the
  changed embedding format and method settings. It needs no additional dependencies or model weights.

Adding metadata is a hypothesis to measure. It can identify an otherwise ambiguous passage,
but may also make many passages in the same article look more similar to the query.
The comparison holds body chunking and selection fixed and measures coverage before any answer calls.

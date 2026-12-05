# BM25 with a larger result allowance and an article cap

This method returns **up to 16 passages**, with **at most six from one original
article**. It keeps the baseline's body-only BM25 scoring, tokenizer, 256-word
passages, and 32-word overlap.

```text
Baseline BM25 ranking → skip articles already contributing six passages
                      → stop at sixteen eligible passages or exhausted matches
```

An article means one stored document, not a publisher. Results retain BM25 order;
there is no arbitrary candidate-pool cutoff, reranker, or extra model call.
If too few articles match, the method returns fewer than sixteen passages rather
than relaxing the article cap.

## Why six?

A read-only comparison on the current 50-question development set found the same
per-question labelled-source and fact coverage for caps of four, five, and six:
**87.7% source coverage and 75.2% fact coverage**, averaged over 42 answerable
questions. Six is the least restrictive of these tied choices. This establishes
a reasoned starting policy, not a universally optimal cap or improved answer
accuracy. No answering-model calls were used in that comparison.

## Shared representation, separate retrieval method

`prepare(instance_path)` calls the baseline's preparation API and reuses
`<instance>/retrieval/bm25/index.sqlite3` when compatible. Selection does not
change the representation, so duplicating or rebuilding that index is unnecessary.
Its stored metadata remains the original baseline metadata. The returned
preparation record identifies `method: bm25_capped` and this method's actual
`top_k: 16` and `max_passages_per_article: 6` selection settings.

The baseline folder and its top-eight `retrieve` remain unchanged. This module
exports the same `prepare` and `retrieve(question, instance_path)` interface.
Every selected passage is an exact original-body slice with complete source
metadata and character locations. The 128-word variant reuses only this module's
small selection helper and stores its different representation separately.

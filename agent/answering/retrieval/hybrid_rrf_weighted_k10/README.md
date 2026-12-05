# Weighted RRF with constant 10

This separate experiment changes **only the RRF constant from 60 to 10** in
the preserved 2:1 BM25/dense method.

```text
BM25 top 100 ── weight 2 ─┐
                        ├─ RRF constant 10 → up to 16 passages, six per article
Dense top 100 ─ weight 1 ─┘
```

The score is `2 / (10 + BM25 rank) + 1 / (10 + dense rank)`.
Ranks start at one; a method contributes zero when the passage is absent.

## Why test this?

The larger constant allowed agreement between searches to displace strong
individual BM25 clues. A smaller constant gives high individual ranks more
influence. This is a fixed hypothesis, not an established optimum or a guarantee
that every missing clue will enter the final context.

## What remains unchanged?

- BM25:dense weights **2:1**, raw candidate depth **100 each**.
- **16** final passages, maximum **six per article**, identical tie-breaking.
- Body-only **128-word passages / 32-word overlap** and existing citation locations.
- Existing BM25 index, passage vectors, model and original question instruction.
- Answering prompt, model settings, questions, references and scorer.

## API and storage

- `prepare(instance_path)` reuses the previous method's read-only validation and
  records this method's identity and settings without mutating shared objects.
- `retrieve(question, instance_path)` uses the same candidate functions and
  weighted fusion code, passing constant 10 explicitly. It returns the standard
  `{text, metadata}` passages.
- No new index, passage embedding build, model download or ingestion is needed.
  Missing or incompatible component indexes fail instead of rebuilding.
- All earlier methods and the selected workflow default remain unchanged.

The benchmark runs retrieval, answering and scoring for all 50 questions. Its
comparisons reuse previous saved results without rerunning or rescoring them.

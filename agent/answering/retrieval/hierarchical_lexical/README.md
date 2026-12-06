# Model-free hierarchical surface

This is a separate standalone experiment. Preparation and retrieval use no
generative model, embedding model, GPU, API credits or network requests. Source
ingestion, the selected hybrid baseline, its indexes and saved scores are intact.

```text
Original article + original metadata
      └─ paragraph sections: target 512 words, maximum 768
            └─ short passages: 128 words, 32-word overlap

Question → BM25 at article / section / passage levels
         → combine section and best-child ranks
         → combine article and best-section ranks
         → up to six articles / five sections per article
         → exact original source sections → existing answerer
```

## Responsibilities

| File | Owns |
| --- | --- |
| `__init__.py` | Existing `prepare()` / `retrieve()` interface and input allowance |
| `sections.py` | Source-preserving paragraph grouping and explicit marker boundaries |
| `index.py` | Three lexical indexes, parent links, reuse and atomic publication |
| `search.py` | Cross-level rank fusion and selection of original parent regions |

## Source organisation

- Blank-line paragraphs are packed toward **512 words**, with a **768-word**
  ceiling. Oversized paragraphs split at sentence/word boundaries. Explicit
  Markdown headings and rules may begin sections; ordinary short lines are
  not asserted to be headings. A generic orphan-avoidance rule can carry a
  short standalone block with the following paragraph.
- Original Unicode characters and whitespace are retained exactly. The
  hierarchy partitions nonblank bodies without gaps or overlapping parents.
  Blank sources have no evidence sections.
- Each parent contains new **128-word / 32-overlap** leaves. These windows are
  built *inside* parents, so expansion cannot cut an anchor across a parent
  boundary. Window sizes match the lexical reference; exact boundary positions
  can differ. This experiment therefore changes more than tree allocation alone.
- No generated labels, descriptions, publisher aliases, handwritten question
  decomposition, entity recognition or source-specific rules.

## Preparation and storage

`prepare(instance_path)` reads the existing source store without adding a batch.
It builds one method-local file:

`data/instances/<instance-id>/retrieval/hierarchical_lexical/index.sqlite3`

The file contains article/section/leaf relationships and three SQLite FTS5
indexes. Articles index their complete original body and supplied metadata once;
sections and leaves index original body text only. Every level uses the existing
Porter/Unicode tokenizer and built-in BM25. No raw scores from different levels
are compared directly.

A complete index is published atomically after source-fingerprint and hierarchy
validation. Source/representation changes require explicit preparation; query
limits and fusion-policy changes reuse the existing representation. Retrieval
fails on missing/stale representations rather than implicitly rebuilding them.

## Question-time policy

1. Search all three levels with the complete original question.
2. Collapse leaf ranks into section ranks at each section's first occurrence.
   Fuse this order with direct section ranks using equal reciprocal-rank weights
   and constant **10**. More leaves do not provide repeated section votes.
3. Collapse resulting section order into article order at each article's first
   occurrence. Nominate the top **eight** from that route and top **eight** from
   direct article ranking. Fuse full ranks equally, then retain up to **six**.
4. Try each selected article's best parent section first, then remaining parent
   sections in their global order, with at most **five** accepted per article.
   All scores are computed once; this is hierarchical allocation, not local
   model reasoning.
5. Skip duplicate/overlapping ranges and whole parents that do not fit the
   context allowance. Return exact original text, unchanged source metadata and
   the existing character-location citation structure.

The allowance is **11,000 locally estimated tokens for the complete answering
input**, including system instructions, question, metadata and JSON. This is
calibrated against the saved baselines: their approximately 7,000 API input
tokens measure approximately 10,700 with this local counter. An initial 7,000
local-token diagnostic supplied substantially less text and is kept separately.
Only the already installed local tokenizer file is read for this estimate—no
model weights or inference are used. Its saved truncation/padding settings are
explicitly disabled so counts see the whole request. This tokenizer is a proxy;
actual answering-model input usage remains the existing benchmark metric.
The matched-local-allowance coverage comparison uses each saved hybrid request's local count as
that question's exact proxy allowance; it is not an exact API-token match.

## Evaluation boundary

Use the unchanged corpus, questions, answerer, prompt, scoring and metrics.
Compare with saved **BM25** as well as **BM25 + mLateOn**. All settings above
are declared first-test heuristics, not established optima. Parent expansion,
new leaf boundaries, article metadata and hierarchy allocation are combined
changes; any observed gain is a property of this complete method.

Coverage-only runs call neither answerer nor judge. They cannot establish answer
accuracy or actual API token consumption. Full answering uses the existing
answerer, judge and benchmark machinery. No new benchmark dataset, CLI flags,
default switch or model-provider functionality is introduced.

## First measured coverage result

All 609 articles prepared in **0.872 seconds**, producing **2,235 sections** and
**11,719 leaf passages** in a **38,227,968-byte** index. At each saved hybrid
question's matching local-token allowance, the fixed fifty-question check gives:

| Measurement | Saved BM25 | Saved BM25 + mLateOn | Lexical hierarchy |
| --- | ---: | ---: | ---: |
| Source coverage | 87.70% | 92.06% | 87.50% |
| Labelled-fact coverage | 71.63% | 77.18% | 80.56% |
| Mean retrieval | 0.055 s | 0.413 s | 0.233 s |

This is an evidence-completeness gain with a source-breadth loss, not proof of
better final answers. Accuracy and actual API input-token consumption were not
measured. All preparation, retrieval and scoring here made zero API, model,
embedding and network calls; saved baselines were neither rerun nor rescored.

[Coverage report](../../../../data/benchmark_runs/MultihopRAG_50-hierarchical-lexical-matched-coverage-20261206T143155752991Z-31c9f34b/report.md).

## Full fifty-question result

The subsequent authorized run reused the prepared index and exactly the same
415 source sections from the primary coverage check. It used the unchanged
answering prompt, provider settings, model snapshot and scorer. Saved references
were neither rerun nor rescored.

| Measurement | Saved BM25 | Saved BM25 + mLateOn | Lexical hierarchy |
| --- | ---: | ---: | ---: |
| Correct answers | 40/50 (80%) | 43/50 (86%) | **41/50 (82%)** |
| Source coverage | 87.70% | 92.06% | 87.50% |
| Labelled-fact coverage | 71.63% | 77.18% | 80.56% |
| Mean retrieval | 0.055 s | 0.413 s | 0.258 s |
| Mean actual answering input | 6,965 tokens | 6,948 tokens | **8,292 tokens** |

The local allowance did **not** match actual API token usage: hierarchy inputs
were **19.35% larger** than hybrid inputs. Tokenizer estimates vary with the
shape and content of the request; the result must not be described as a
matched-cost comparison.

Against hybrid, no previously wrong answer became correct; Q5 and Q46 became
incorrect abstentions after source coverage fell. The hierarchy retrieves more
labelled facts on average, but broader source discovery is weaker. This first
design does **not** beat the selected hybrid. No default was changed.

The run completed in **347.5 seconds** with 50 answer calls, 35 judge calls,
zero invalid responses and zero judge errors. Preparation and retrieval still
made zero model calls. All 199 protected files retained their hashes and
modification times. Latencies are observations from separate runs, not a
controlled speed benchmark.

[Full report](../../../../data/benchmark_runs/MultihopRAG_50-20261206T143849587380Z-ac3b6f47/report.md) ·
[Comparison, including reranker](../../../../data/benchmark_runs/MultihopRAG_50-20261206T143849587380Z-ac3b6f47/comparison.md).

# Standalone hierarchical surface

**Status: suspended, unfinished LLM-preparation prototype.** The two-article
pilot completed 23 Cisco generation calls, then stopped before index publication
on an overlong neural-directory input. The native tokenizer's saved truncation
setting caused its length check to underestimate that input. Do not start full
preparation with this prototype unchanged. Valid generation replies remain in
the pilot's method-local cache. The later `hierarchical_lexical` experiment uses
neither generation nor embeddings and is independent of this failed build.

This experimental method chooses the complete evidence context. It does not
append to, invoke or preserve the baseline hybrid's sixteen passages. The
ordinary agent still defaults to `hybrid_bm25_mlateon`; earlier indexes and saved
results are unchanged.

```text
Source ingestion (unchanged)
       ↓
prepare(): Cisco section descriptions + local matching representations
       ↓
Original question
  ├─ search article directories ──────────────┐
  └─ search sections → best-section parents ──┤
                                            ↓
                  fuse article routes → up to six articles
                                            ↓
                  original sections → up to five per article
                                            ↓
                  existing answerer, citations and evaluation
```

## Files and boundaries

| File | Responsibility |
| --- | --- |
| `__init__.py` | Existing `prepare(instance_path)` / `retrieve(question, instance_path)` contract |
| `preparation.py` | Source snapshots, text blocks, Cisco calls, validation, reuse and usage records |
| `prompts.py` | Source-only instructions for section grouping and descriptions |
| `index.py` | Atomic SQLite publication, lexical/neural indexes and global node matching |
| `search.py` | Rank fusion, article nomination and context allocation |

## Preparation

- Original source bodies, arbitrary metadata, document IDs/hashes and ingestion
  batches remain in `source.sqlite3`; preparation reads that store without
  rewriting it or holding a source transaction during model calls.
- Split blank-line paragraphs into exact source blocks. Split oversized
  paragraphs at sentence/word boundaries. A model call sees at most **2,000
  source words / 24 blocks** and proposes contiguous sections of at most **800
  source words**, labels up to **16 words** and descriptions up to **80 words**.
  These are initial engineering bounds, not established optima.
- Generation uses the shared `call_llm()` boundary and requires **Cisco** when
  a new call is needed. The current configured model is selected by the existing
  `llm_provider/.env`; there is no new provider configuration or automatic retry.
  The preparation response allowance is **4,096 output tokens** per call.
- Questions, reference answers and evidence labels are never preparation
  inputs. Python validates complete, ordered block coverage and computes source
  offsets itself. Generated prose never becomes source evidence.
- One article directory contains its original metadata and every section's
  label/description. FTS5 searches that directory at article level and original
  section text plus label at section level. Local mLateOn searches directory
  text and section labels/descriptions. Long neural directories are packed at
  entry boundaries, scored by their strongest part and never silently truncated.
- Per-unit completed work is reused by original document hash, exact prompt,
  generation settings and safe model identity. Stop on invalid/truncated/failed
  replies; completed work remains resumable. Failed attempts retain safe usage
  and error records. Changing only retrieval limits does not regenerate the
  representation or repeat paid preparation.

Runtime files are confined to
`data/instances/<instance-id>/retrieval/hierarchical/`:

- `preparation.sqlite3`: input/output records, validation status and safe usage
  per attempted generation unit, including failed attempts.
- `index.sqlite3`: completed article/section records, FTS5 and token vectors.
  A temporary replacement is published only after validation and a source
  fingerprint recheck. Source changes make an older representation ineligible.

Descriptions may still omit or misstate facts despite structural validation.
The first implementation also imposes work-unit boundaries on section grouping;
pilot review must check whether these separate headings from their subjects.
Blank sources have no evidence sections and cannot consume article slots.

## Question-time ranking and selection

1. Encode the whole original question once. Score all saved neural nodes and
   obtain lexical ranks; retain full global rankings.
2. At each level, fuse word and neural ranks as
   `2/(10 + word_rank) + 1/(10 + neural_rank)`.
3. Collapse section order to article order at each parent's first appearance.
   Many matching children therefore do not give one article multiple votes.
4. Nominate the top **eight** directory articles and top **eight** section-derived
   articles. Fuse the full two article ranks equally using reciprocal ranks with
   constant **10**, then retain at most **six articles**. Cutoffs affect nomination;
   an article retains the other route's contribution beyond its cutoff.
5. Try each selected article's strongest section first. Then try remaining
   sections in global section order, allowing at most **five per article**.
   Child scores are reused; no local re-ranking or new reasoning is implied.
6. Skip duplicate/overlapping regions and whole sections that cannot fit. The
   first context bound is **7,000 locally estimated tokens**, including the
   unchanged answering prompt, question, JSON wrappers and citation metadata.
7. Return only exact original source sections with unchanged metadata and
   character-location citations. No generated directories, descriptions or
   internal IDs enter the answering evidence. Retrieval never calls an LLM or
   prepares missing/stale indexes implicitly.

The local counter is the already installed mLateOn tokenizer, **a proxy for the
answering model's token count**. Actual provider-reported answering tokens remain
the existing evaluation metric. Do not present the local bound as an exact API
limit or assume it exactly matches the baseline's measured 6,948-token mean.

## Evaluation and state

The six existing measurements, questions, corpus, answerer, prompt and scorer
remain unchanged. Compare new results with saved baselines without rerunning or
rescoring them. The six-article/five-section limits and inherited fusion settings
are testable starting policies, not claims of optimality or complete coverage.

Use explicit `prepare(instance_path)` before running `retrieve()`. The existing
experiment selection boundary can substitute this prepare/retrieve pair for a
benchmark run. No new CLI options, shared API fields or default switch are added.
Preparing this method does not itself start answering or benchmark scoring.

Preparation totals after interruption must be summed across all saved attempts;
the returned preparation counters describe work performed by that invocation.

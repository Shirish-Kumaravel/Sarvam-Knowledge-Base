# Publisher-aware evidence gathering

This separate retrieval experiment adds source-linked BM25 searches to the
existing hybrid search and balances their passages without a neural reranker.

```text
Question ── conservative publisher/clause rules ── scoped BM25 queues
    └────── existing full-question hybrid ──────── fallback queue
                                                       ↓
                                 Round-robin across the queues
                                                       ↓
                                  16 passages, six per article
```

## Where each file fits

- `catalogue.py` prepares a disposable SQLite projection of article IDs,
  publisher names and publication dates. Source records and ingestion batches
  remain unchanged.
- `question.py` uses publisher names from those documents and general reporting
  constructions to identify clear search blocks. It makes no LLM call and
  receives no benchmark labels, answers or question IDs.
- `__init__.py` searches the existing indexes, allocates passage slots across
  the queues, and returns the standard `{text, metadata}` passage list.

## Query-time steps

1. Recognize clear source-linked clauses. Ambiguous publisher lists or source
   scopes stay with the whole-question search; the parser does not claim to
   understand every separate fact.
2. Run body-text BM25 for each block, filtering article membership by publisher
   **before** the top-100 limit. An explicit `published on DATE` restriction may
   additionally match the source's original publication calendar day.
3. Independently run the unchanged full-question hybrid: raw top 100 from BM25
   and dense, weighted RRF **2:1 / constant 10**, then a 100-passage shortlist.
4. Cycle through the block queues in question order, then the full-question
   queue. Each gets one eligible passage per turn. Skip exact duplicates and
   articles already contributing six passages; stop at sixteen or exhaustion.
5. Read the exact selected body ranges and attach their original source
   metadata, source-version hash and character locations.

Repeated mentions of one publisher can create separate queues for separate
claims. The article cap applies to article identity, not to publisher identity.
Overlapping but nonidentical passage windows remain distinct, as before.

## Controls and limits

- Existing **128-word passages / 32-word overlap**, source files and both passage
  indexes are reused. Preparation creates only
  `retrieval/metadata_aware/catalogue.sqlite3` within the instance.
- Original publisher/date metadata remains intact for citations. UTC timestamps
  are projected only when their timezone is known; publication-day filtering
  retains the original recorded day.
- Before/after publication comparisons are questions to check, never positive
  filters that assume the comparison is true. Event dates are not automatically
  interpreted as publication dates. Negation is preserved as question text.
- The union can exceed 100 candidates because each block has its own allowance.
  Only the final sixteen reach the existing answerer. Actual answering input
  tokens and complete retrieval time must be measured.
- An allocated passage is a search hit, not proof that a requirement is
  supported. Sparse wording can miss paraphrases or contradictory evidence,
  and a wrong source-to-clause assignment can hurt selection.
- There is one existing full-question embedding call; no per-block embedding,
  question-planning LLM, graph extraction or reranker call.
- `prepare(instance_path)` and `retrieve(question, instance_path)` expose the
  same interface as the earlier methods. Benchmark selection is process-local;
  this experiment does not change the ordinary workflow import.

This is a test of a complete retrieval design, not an isolated change to the
reranker. Compare with frozen baselines and inspect parser assignments as well
as coverage, answer accuracy, token use and latency.

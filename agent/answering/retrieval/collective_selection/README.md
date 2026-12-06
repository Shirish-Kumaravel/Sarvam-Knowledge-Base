# Collective evidence selection

Use the original BM25 + mLateOn candidate collection, but select passages for
their **additional coverage of the question**. This is a separate method. The
selected default, original indexes, source records and saved results stay intact.

```text
Original question → existing BM25 top 100 + mLateOn top 100
                  → complete unique candidate collection
                  → per-question-token semantic match profiles
                  → greedily choose additional coverage
                  → 16 original passages / maximum 6 per article
                  → unchanged answerer and scorer
```

## Files

| File | Responsibility |
| --- | --- |
| `__init__.py` | Reuse indexes, discover the same candidates and return original sources |
| `profiles.py` | Keep token-level maxima normally summed into one passage score |
| `selection.py` | Choose complementary passages and record each step's coverage gain |

## Fixed experiment

- Reuse all original body-only **128-word / 32-overlap** passage vectors and
  the aligned flat BM25 index. No ingestion, index construction, document
  embedding or preparation generation is performed.
- Keep the original raw **100 candidates per branch**, before any article cap.
  The question is encoded once. Candidate discovery uses the unchanged mLateOn
  scalar scorer; no new approximation changes the semantic shortlist.
- Preserve every unique candidate. The original **2:1 RRF / constant 10** orders
  candidates solely for breaking exact selection ties. **RRF is not the new
  selection objective.** There is no hierarchy or article-first gate.
- For each candidate and retained question token, compute its best similarity
  to any token in that passage. Use the installed scorer's bounded chunking,
  original float16 dot products and padding exclusion; return float32 maxima.
- Start each question token's coverage at zero. At every step choose the
  passage with the largest increase in the sum of best covered token matches.
  Negative similarities add no coverage. All retained query tokens, including
  the encoder's trained markers, receive equal weight; no question parsing,
  entity rules, publisher rules or learned weights are added.
- Return up to **16 passages**, maximum **6 per article**. Keep filling the
  allowance if remaining gains reach zero, using candidate order for ties.
  Overlapping source windows remain permitted as in the saved baseline.

The current source text, metadata and exact character ranges are returned
unchanged. The input allowance is the same passage count and sizes as the flat
baseline, not an exact token cap; actual API input usage is measured separately.
The question, model, prompt, references and scoring stay unchanged. No follow-up
question, new generative call, CLI flag or default switch is introduced.

## Hypothesis and limits

The candidate collection already contains substantially more labelled evidence
than the final baseline context. Rewarding new query-token coverage may retain
complementary clues that independent rankings discard. This applies the
collective-coverage objective described in
[DISCo, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/6ded182245f8e4db3963d2027174133d-Paper-Conference.pdf)
directly to our small candidate collection; it does not implement that paper's
large-scale approximate index.

Semantic token coverage is a matching proxy. It does not establish factual
support, negation, source attribution or compatibility of different claims.
Generic/marker tokens can influence selection, and zero-gain filling can add
redundancy after saturation. Those are declared first-test choices rather than
benchmark-specific repairs. Candidate misses and clipped quote boundaries can
remain. Preparation cost, retrieval time, actual answering tokens and the
unchanged quality metrics will be checked against saved results.

## Fifty-question result

| Measurement | Saved BM25 + mLateOn | Collective selection |
| --- | ---: | ---: |
| Correct answers | **43/50 (86%)** | 39/50 (78%) |
| Source coverage | **92.06%** | 86.71% |
| Labelled-fact coverage | **77.18%** | 61.71% |
| Mean retrieval | **0.413 s** | 0.443 s |
| Mean actual answering input | 6,948 tokens | **6,821 tokens** |
| Invalid responses / judge errors | 0 / 0 | 0 / 0 |

**Do not replace the selected baseline with this version.** It gains Q41/Q49
and loses Q5/Q8/Q17/Q21/Q28/Q34. All eleven incorrect answers are abstentions;
there are no malformed-response or judge failures to explain the regression.

The independent audit excludes a token-scoring or selector implementation bug:

- Every question has the exact original candidate set **and** RRF tie order.
- Summing the raw profiles reproduces the original mLateOn top-hundred order
  for all fifty questions. Pure replay reproduces all **800 selections**, gains
  and accumulated matching scores exactly.
- The matching objective improves over the saved hybrid's selected set on all
  fifty questions while labelled-fact coverage declines. Selected contexts use
  **12.2 articles on average versus 8.26**, but omit more required source facts.
- Every sixteenth selection still has positive gain, so zero-gain filling is
  not the observed cause. The objective rewards new token similarities that
  need not preserve the requested entity, event or publisher relationships.

There are real local successes: Q49 gets the missing profound-effect region;
Q41 gets the personal-gain and recruitment conditions. In Q22, however, the
chosen Polygon region discusses Diablo IV crunch rather than supplying the
complete Epic-specific condition. In Q26, similar lying/wealth language in the
rolling TechCrunch report does not substitute for the requested Fortune and
weekly-roundup source roles. Literal clipping remains a scoring limitation,
but cannot explain away the overall source and answer regressions.

All **37 focused tests** passed. Both existing indexes were reused; document
encoding and preparation generation stayed zero. The experiment made fifty
local query encodings for coverage and fifty for live answering, **50 answer
calls / 31 judge calls**, and completed in **406.9 seconds** including coverage.
All live contexts matched the coverage check, and all **232 protected files**
were unchanged at completion. No baseline was rerun or rescored; no default
was changed. The result evaluates this objective/model/candidate configuration,
not every possible system that selects evidence collectively.

[Full report](../../../../data/benchmark_runs/MultihopRAG_50-20261206T172233183338Z-8e61f661/report.md) ·
[Saved-reference comparison](../../../../data/benchmark_runs/MultihopRAG_50-20261206T172233183338Z-8e61f661/comparison.md) ·
[Independent coverage audit](../../../../data/benchmark_runs/MultihopRAG_50-collective-selection-coverage-20261206T172203246539Z-d52bd2da/coverageaudit.md).

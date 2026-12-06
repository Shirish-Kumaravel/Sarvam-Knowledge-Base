# Planned hybrid retrieval

Use one question-only planning call to distinguish which claim needs which
source, then gather their evidence with the existing BM25 + mLateOn indexes.
**Selected as the final method on 7 December 2026.** It is now the ordinary
agent/CLI/benchmark default, using the existing Cisco configuration. Previous
methods and saved baselines remain available and unchanged.

```text
Question + original publisher labels
           ↓
One Cisco planning call → source-linked requirements
           ↓
Original whole-question hybrid + requirement hybrid queues
           ↓
16 original passages, maximum 6 per article
           ↓
Unchanged answering prompt, model and scorer
```

## Responsibilities

| File | Responsibility |
| --- | --- |
| `planning.py` | Question-only prompt, one provider call, structural validation and fallback |
| `search.py` | Dynamic metadata, source-scoped hybrid ranking and evidence allocation |
| `__init__.py` | Existing prepare/retrieve interface and original source materialization |

The public `retrieve(question, instance_path)` still returns a passage list.
The workflow uses `retrieve_with_details()` to receive those same passages and
the existing planner record from one shared execution. The common query recorder
saves the planner's exact request, raw reply, requirements, usage and fallback
under the returned response's `retrieval` field. No second planning call is made.

## Planning boundary

The planner receives only the original question and publisher names from the
instance's metadata. It sees no article bodies, retrieved passages, reference
answers, evidence labels or benchmark IDs. The existing shared provider supplies
the configured model; this experiment requires the current Cisco configuration.
No provider-specific authentication is added to the agent.

One call can produce up to six independent requirements, each with a verbatim
question span, a self-contained search query, an optional canonical publisher,
and a verbatim source-name span. The 1,536-token output cap bounds plan size.
Publication ordering remains for the answerer; no inferred date filter is added.
The planner must not invent answer entities or use outside knowledge to fill
the question's gaps. Ambiguous source associations should remain unfiltered.

Structural validation checks exact JSON, required keys, span locality and source
membership. It does **not** prove semantic correctness of a decomposition or
source association. Invalid/truncated output or a provider error falls back to
the original hybrid without a repair call or retry. Planner records expose
those cases in the experiment.

## Search and selection

- Reuse the original **128-word / 32-overlap** BM25 and body-only mLateOn
  representations. Preparation makes no generation or document-embedding calls
  and writes no metadata projection; the small catalogue is held in memory.
- Retain the original whole-question hybrid and one hybrid queue per planned
  requirement. All needs are fixed before retrieval; branch scoring runs
  serially on the shared local encoder in one phase, without follow-up searches.
- Each queue preserves **100 BM25 + 100 semantic candidates**, with the
  original **2:1 weights / RRF constant 10**. A requested canonical publisher
  restricts both branches **before** their candidate limits. A null publisher
  remains unfiltered. No handwritten publisher/clause grammar is used.
- Give the original queue the first turn, then each requirement queue a turn,
  repeating until sixteen passages or no eligible evidence remain. Skip exact
  duplicate ranges and enforce **six per article** across all queues. Equivalent
  claims from different sources stay separate evidence.
- The original query branch is preserved; its entire old sixteen-passage
  context is not guaranteed. With no valid requirements, the single queue
  reproduces the saved hybrid selection. A queue's allocation does not certify
  that its passage actually satisfies the need.

Return only original text, original metadata and exact character locations.
The planner's own prose and requirement labels are not answer evidence.

## Measurement

The existing six scorer metrics stay unchanged. Retrieval time includes the
actual planning call and local branch searches. Existing input-token statistics
measure answering only. Planner input/output usage, identity and latency are
saved separately in `response.retrieval.planning.stats`; unknown usage remains
unknown. Response statistics expose answering/planning call counts separately,
and `model_calls` counts both, including a failed planner attempt.
The word/passages allowance is unchanged, not an exact API-token budget.

No new CLI option, source ingestion policy or follow-up infrastructure is added.
Default preparation builds/reuses the two component representations before the
strict retrieval method validates them. Index preparation makes no planning
call. The final selection reuses the completed comparison below; its promotion
does not rerun or rescore any benchmark.

## First 50-question result

| Measurement | Saved BM25 + mLateOn | Planned hybrid |
| --- | ---: | ---: |
| Correct answers | 43/50 (86%) | **48/50 (96%)** |
| Source coverage | 92.06% | **96.63%** |
| Literal labelled-fact coverage | 77.18% | **83.53%** |
| Mean retrieval, including planning | 0.413 s | 7.948 s |
| Mean answering input | 6,947.96 tokens | 6,916.20 tokens |
| Mean answering + planning input | 6,947.96 tokens | 8,001.06 tokens |

One Cisco planning attempt per question averaged **7.175 seconds**, with
54,243 input / 30,186 output tokens across the run. One invalid plan fell back
to the original hybrid. Five answers improved, with no answer-correctness
losses. Q13 still mishandled negation; Q22 still lacked key evidence. One
copied citation fingerprint was wrong, producing 99.39% citation integrity.

This is one trial on a repeatedly inspected development set. Correctness is
not proof that every condition has complete cited support: Q5 and Q35 lose
some labelled evidence, and Q50 remains incompletely covered. The default
was unchanged when that experiment completed; the later final selection promotes
this method. Coverage averages 42 answerable cases; accuracy includes
eight insufficient-information cases. Timings come from separate runs.

[Full report](../../../../data/benchmark_runs/MultihopRAG_50-20261206T174830208647Z-5e729fce/report.md) ·
[Saved-reference comparison](../../../../data/benchmark_runs/MultihopRAG_50-20261206T174830208647Z-5e729fce/comparison.md) ·
[Exact plans and additional cost](../../../../data/benchmark_runs/MultihopRAG_50-20261206T174830208647Z-5e729fce/planning_summary.md).

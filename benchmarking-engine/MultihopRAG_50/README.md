# MultihopRAG_50

**50 selected questions over all 609 articles.** The existing benchmark was corrected in place: one directory, one active question file and the same command. Original article content and native question shape are retained; some question wording and evidence targets have local corrections.

Read [SELECTION.md](SELECTION.md) for coverage and [AUDIT.md](AUDIT.md) for the repair decisions. [data/repairs.json](data/repairs.json) records exact before/after edits; it is not another runtime benchmark.

## Run

From the project root:

```sh
.venv/bin/python benchmarking-engine/MultihopRAG_50/run.py
```

Without an instance ID, the command creates an instance and ingests the articles. To reuse an existing instance and skip ingestion:

```sh
.venv/bin/python benchmarking-engine/MultihopRAG_50/run.py --instance INSTANCE_ID
```

The existing instance must contain exactly this benchmark's source documents, including metadata. Document order, internal IDs, and repeated ingestion do not affect the check. An unknown instance or a different corpus stops the run before any model calls.

Both paths prepare or reuse the selected search index, ask all 50 questions, then score the saved responses. Every invocation saves a separate run under `data/benchmark_runs/MultihopRAG_50-<run-id>/`.

The final method is [Cisco-planned BM25 + mLateOn](../../agent/answering/retrieval/planned_hybrid/README.md), wired through `agent/answering/workflow.py`. One question-only planner call identifies source-linked requirements; original-question and requirement searches use raw top 100 per branch, weights 2:1 and constant 10. Round-robin selection returns 16 passages with at most six per article. Passages remain 128 words with 32-word overlap. Default preparation builds or refreshes BM25/mLateOn representations when required and reuses compatible indexes. Local mLateOn assets and the supported Apple GPU runtime are required; no local generation model or reranker is used. Source ingestion remains separate from representation preparation. Earlier retrieval methods remain available.

## Final selection and saved reference

The user ended retrieval research and selected this method on **7 December
2026**. Its unchanged saved run
**`MultihopRAG_50-20261206T174830208647Z-5e729fce`** achieved **48/50 correct
(96%)**, **96.63% source coverage**, **83.53% labelled-fact coverage**, and
**7.948 s** mean retrieval including planning. Mean answering input was
**6,916.20 tokens**; combined answering/planning input was **8,001.06 tokens**.
[Final-method report](../../data/benchmark_runs/MultihopRAG_50-20261206T174830208647Z-5e729fce/report.md) ·
[Cost and saved-reference comparison](../../data/benchmark_runs/MultihopRAG_50-20261206T174830208647Z-5e729fce/comparison.md).

The fast BM25 + mLateOn baseline remains the unchanged **43/50** run
`MultihopRAG_50-20261206T114014464802Z-c516eb33`. The previous reranker remains a
**45/50** quality reference. Promotion changes the ordinary default, not any
saved experiment, question label, scoring rule or prompt. No benchmark is rerun
or rescored as part of the switch.

The local-planner pilot and hierarchy/reranker experiments are retained as
research evidence. Further experiments are stopped. Follow-up questions remain
disabled. The 96% result describes this repeatedly inspected, locally corrected
development subset; it does not establish complete claim grounding or full-
benchmark performance.

## Python API

From the project root, load this benchmark's runner:

```python
from importlib import import_module

run_benchmark = import_module("benchmarking-engine.MultihopRAG_50.run").run_benchmark
result = run_benchmark(instance_id="INSTANCE_ID")
```

Omit `instance_id` to create and ingest a new instance. The function returns run information, including `instance_id`, `instance_reused`, `run_dir`, status, and response/scoring counts. The CLI calls this same function.

The earlier 74% BM25 result predates the question/evidence repairs and the simplified scorer. Keep it as a historical result; the current reference above uses the repaired questions and current scorer. Do not regenerate historical reports with changed reference labels.

## Scoring

The scorecard separates retrieval, answer quality, input-token usage and citation diagnostics:

| Measurement | Per-question calculation | Evaluated by |
| --- | --- | --- |
| Retrieval time | Planning, search and passage construction, excluding index preparation and the answering call | Code |
| Source coverage | Labelled article URLs represented by verified passages / labelled URLs expected | Code |
| Fact coverage | Labelled source/fact pairs found in verified passages / labelled pairs expected | Code |
| Citation integrity | Valid, used citation mappings / total citation targets | Code |
| Distinct cited documents | Unique article URLs among valid, used citations | Code |
| Answer correctness | Correct or incorrect compared with the reference answer | Correctness judge, except deterministic abstentions |
| Input tokens | Provider-reported tokens in the entire answering request | Code; whole-run mean over questions with recorded usage |

Source and fact coverage are N/A for null questions. Citation integrity is N/A for an abstention with no citations; a substantive answer without citations fails integrity. The overall citation percentage averages applicable per-question percentages instead of pooling all citations. Correctness includes all scheduled questions; an incomplete judgement leaves overall accuracy unavailable.

Coverage uses exact labelled wording after whitespace normalization, from the correct source. Overlapping or adjacent verified spans can jointly contain a fact. Alternative wording is not automatically credited by this deterministic measurement.

Citation integrity checks markers, mappings, original source metadata and exact passage locations. It does not judge whether the cited text proves the answer. There are no claim-support or synthesis scores. Efficiency measurements are retrieval time and answering input tokens. Input tokens include instructions, the question, passages, metadata and formatting; correctness-judge tokens are excluded. Missing usage is N/A, never zero. Average input-token usage includes null questions and abstentions when their usage is recorded.

The ordinary response now also saves the exact planner trace under `retrieval`.
Its `planning.stats` contains separate provider usage and time. The six existing
scorer metrics retain their definitions; the input-token headline is still
answering-only. `stats.model_calls` is the total of `answer_model_calls` and
`planning_model_calls`. A failed/invalid planner attempt is counted and recorded
before the original-question hybrid fallback; it does not trigger a retry.

## Offline citation audit

To rebuild the packaged saved results from a clean checkout, without credentials or model files:

```sh
python3 benchmarking-engine/MultihopRAG_50/reproduce.py
```

See [offline reproducibility](reproducibility/README.md) for the bundled evidence, verification rules and output locations. This recomputes metrics using original saved judge replies; it does not run the answering model or retrieval again.

```sh
.venv/bin/python benchmarking-engine/MultihopRAG_50/citation_audit.py
```

This reads saved responses from compatible runs, including paired-answer replays and partial runs, and reuses the existing citation checker. It makes no model, retrieval or judge calls. Simulated demonstrations and incompatible corpora are excluded. Original answers, scores and reports remain unchanged; a separate `data/benchmark_runs/MultihopRAG_50-citation-audit-<timestamp>/` contains the audit report, question-level checks and preservation hashes.

Counts refer to unique articles, not passages or publishers. Abstentions are separate; malformed answers have an unknown count. Future benchmark reports include the count per question and its mean over assessed non-abstaining answers. Older scores lacking the field remain N/A unless separately audited. Neither citation integrity nor document count establishes semantic claim support.

## Reports and saved inputs

**Open `report.md` first.** Overall statistics appear first, followed by a question-wise results table. Each question then shows:

- **Query** — visible
- **Benchmark solution** — collapsible, saved reference data
- **Retrieved info** — collapsible, saved passages, metadata and retrieval time
- **Agent response** — collapsible, saved response data
- **Scoring** — visible table of the five existing metrics, input tokens and counts

The three collapsible blocks display saved data without narrative summaries. Nested JSON in the agent response is expanded for readability; saved responses remain unchanged. Full raw scoring records remain in `scores.jsonl`. The source corpus is shared and pinned once per run. Rendering makes no model calls.

A completed run directory contains `run.json`, `preparation.json`, `responses.jsonl`, `scores.jsonl`, `summary.json`, and `report.md`. A new-instance run also contains `ingestion.json`; a reused-instance run records `instance_reused: true` and `ingestion_batch_id: null` without creating a batch. Instance sources and query logs are under `data/instances/<instance-id>/`. These runtime files are ignored by Git.

## Boundaries and failures

Only original article bodies and metadata are ingested. Only the question text is sent to `agent.ask()`. Reference answers and evidence labels stay in the benchmark engine. The runner uses public agent APIs to create or open instances, check corpus contents, ingest when needed, prepare search, ask and close.

All answers are collected before scoring. A valid, non-abstaining answer to an answerable question needs at most one correctness-judge call through `llm_provider/.env`; null cases and abstentions are checked by code. The judge receives only the question, agent answer and reference answer. It does not assess citations, retrieved context or reasoning.

Malformed agent output is a scored failure: retrieval measurements remain available and no judge request is made. A judge failure leaves correctness unknown and stops the run, preserving completed work. The only run option is `--instance` (plus standard help); there are no automatic retries or runtime dataset downloads.

## Source and checks

MultiHop-RAG is by **Yixuan Tang and Yi Yang**, 2024. [Dataset](https://huggingface.co/datasets/yixuantt/MultiHopRAG) · [Repository](https://github.com/yixuantt/MultiHop-RAG) · [Paper](https://arxiv.org/abs/2401.15391).

The upstream revision is `71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82`, with declared [ODC-BY](https://opendatacommons.org/licenses/by/1-0/) licensing. `data/manifest.json` pins this folder's files. These scoring definitions are ours, rather than a claim of identical scoring to the publication.

```sh
.venv/bin/python -m unittest discover -s benchmarking-engine/MultihopRAG_50/tests -v
```

Offline checks use simulated provider replies and no model credits.

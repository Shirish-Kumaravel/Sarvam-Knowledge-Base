# MultiHop-RAG

**Full public benchmark: 2,556 questions over all 609 articles.** This folder owns its data, loader, runner and scorer. Its distributed corpus and question records are unchanged.

For quick development, use the independent [MultihopRAG_50](../MultihopRAG_50/README.md) folder. Neither benchmark imports its dataset or runner from the other.

## Run

From the project root:

```sh
.venv/bin/python benchmarking-engine/MultiHopRAG/run.py
```

Without an instance ID, the command creates an instance and ingests the articles. To reuse an existing instance and skip ingestion:

```sh
.venv/bin/python benchmarking-engine/MultiHopRAG/run.py --instance INSTANCE_ID
```

The existing instance must contain exactly this benchmark's source documents, including metadata. Document order, internal IDs, and repeated ingestion do not affect the check. An unknown instance or a different corpus stops the run before any model calls.

Both paths prepare or reuse the selected search index, ask all 2,556 questions, then score the saved responses. Every invocation saves a separate run under `data/benchmark_runs/MultiHopRAG-<run-id>/`.

The final workflow selects [Cisco-planned BM25 + mLateOn](../../agent/answering/retrieval/planned_hybrid/README.md): one source-linked planning call, original-question and requirement searches, then 16 original 128-word passages with 32-word overlap and at most six per article. Component indexes are built/reused separately from source ingestion. Exact planner outputs and usage are saved with each response. The completed 96% result belongs to the locally corrected fifty-question development set, not this full public benchmark; this full benchmark has not been rerun for the final selection.

## Python API

From the project root, load this benchmark's runner:

```python
from importlib import import_module

run_benchmark = import_module("benchmarking-engine.MultiHopRAG.run").run_benchmark
result = run_benchmark(instance_id="INSTANCE_ID")
```

Omit `instance_id` to create and ingest a new instance. The function returns run information, including `instance_id`, `instance_reused`, `run_dir`, status, and response/scoring counts. The CLI calls this same function.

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
.venv/bin/python -m unittest discover -s benchmarking-engine/MultiHopRAG/tests -v
```

Offline checks use simulated provider replies and no model credits.

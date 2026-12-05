# MultiHop-RAG: ingest and ask

**Full benchmark:** all **609 articles** and all **2,556 public questions**, with retrieval, answer, and citation scoring. The agent currently uses blank retrieval.

For the fixed 50-question development benchmark, use [MultihopRAG_50](../MultihopRAG_50/README.md). The agent currently receives each question independently with an empty search-results list; article content is not yet added to the model context. A useful retrieval comparison must wait until search is connected.

## Run

From the project root:

```sh
.venv/bin/python benchmarking-engine/MultiHopRAG/run.py
```

This creates a fresh instance, ingests the entire corpus in one batch, and asks 2,556 questions. It then scores the saved responses with the same configured model as judge, using `llm_provider/.env`. A complete run makes **up to 5,112 model calls: 2,556 answers and 2,556 judgements**. Invalid agent responses are recorded as failures without a judge call. There are no additional dependencies or command-line options.

This command always uses the complete local question file, in public order. Its run folders are named `MultiHopRAG-<run-id>`. The separate 50-question benchmark has its own files, loader, and runner.

## What each file does

```text
MultiHopRAG/
├── dataset.py              Verify the snapshot; load source records and question-only records
├── run.py                  Collect agent responses, then score them
├── scoring.py              Calculate retrieval metrics and aggregate scores
├── judge.py                Judge answer and citation quality from saved inputs
├── report.py               Render overall and per-question results for reading
├── data/
│   ├── corpus.json         Original public articles, unchanged
│   ├── MultiHopRAG.json    Original questions and reference information, unchanged
│   └── manifest.json      Download revision, URLs, hashes, sizes, and counts
└── tests/
    ├── test_run.py         Agent boundary and scoring pipeline checks
    ├── test_scoring.py     Retrieval metrics and summary calculations
    └── test_judge.py       Judge inputs, output format, and failures
```

## Agent inputs

- Each article becomes `{body, metadata}`. `body` is the exact original article text. `metadata` is a JSON object containing its title, author, source/publisher, publication date (`published_at`), category, and URL. Null authors remain null.
- Ingestion stores these separately; it does not add metadata to the body. Formatting them for retrieval or model context belongs to future search preparation.
- Only the public `query` string is passed to `agent.ask()`. Reference answers, question categories, and evidence labels stay in the benchmark data and are not ingested or added to model messages.
- The runner uses only public agent operations. It does not inspect SQLite or implement its own retrieval, answering, or provider configuration.

## Saved results

```text
data/benchmark_runs/MultiHopRAG-<run-id>/
├── report.md               Start here: overall statistics, then question details
├── run.json                Instance ID, snapshot identity, progress/status
├── ingestion.json          Batch and internal document metadata returned by ingestion
├── responses.jsonl         One collected agent response per line, in question order
├── scores.jsonl            Per-question metrics and judge explanations
└── summary.json            Overall metrics and breakdowns by question type
```

Instance sources and detailed question records remain under `data/instances/<instance-id>/`. All runtime data is ignored by Git. A failed request stops the run; collected responses, ingestion, and completed scores are retained. There are no automatic retries or resumption.

The CLI prints `report.md` when the run finishes. Its order is overall statistics, question-type breakdown, question overview, then per-question answers, metrics, source checks, and judge explanations. Expandable details contain complete citation metadata and retrieved passages. Failed or interrupted runs receive a partial report. Rendering reads the saved records and makes no model calls.

## Scoring

1. Calculate labelled-source coverage, labelled-fact text coverage, complete-evidence recovery, and retrieval time deterministically. Match sources by URL and use original article positions to account for adjacent passage boundaries.
2. Give the judge the exact agent request, raw response, and reference record. Judge answer correctness independently from citation support. Grounding must come from passages actually supplied to the agent; the reference answer and evidence labels are not additional supplied evidence.
3. Save per-question scores and judge explanations, then aggregate overall and by question type. Null questions have no retrieval-coverage denominator. Invalid responses and judge failures remain explicit; incomplete judging leaves answer accuracy unavailable.

Only retrieval time is scored as an efficiency measurement. Agent token counts and other timings remain in the raw records. These are our scoring definitions, rather than a claim of identical scoring to the published benchmark.

## Data provenance and attribution

- **Dataset:** MultiHop-RAG, by **Yixuan Tang and Yi Yang**, 2024.
- **Official sources:** [repository](https://github.com/yixuantt/MultiHop-RAG), [author's dataset](https://huggingface.co/datasets/yixuantt/MultiHopRAG), [paper](https://arxiv.org/abs/2401.15391).
- **Pinned dataset revision:** `71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82`.
- **Declared dataset license:** [Open Data Commons Attribution License, ODC-BY](https://opendatacommons.org/licenses/by/1-0/).
- The distributed raw files are unchanged. Our adapter separates each original body from its source metadata. The complete question file retains its original wording and public order.

## Offline verification

```sh
.venv/bin/python -m unittest discover -s benchmarking-engine/MultiHopRAG/tests -v
```

These tests simulate model replies and do not use API credits.

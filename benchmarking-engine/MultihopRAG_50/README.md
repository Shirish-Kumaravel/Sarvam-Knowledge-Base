# MultihopRAG_50

**609 articles and the same 50 selected questions, stored in the original dataset format.** This benchmark has its own data, loader, and runner. It does not read or import another benchmark folder.

## Files

```text
MultihopRAG_50/
├── dataset.py              Read and verify this folder's data; adapt agent inputs
├── run.py                  Create → ingest → ask → score → save results
├── scoring.py              Calculate retrieval metrics and aggregate scores
├── judge.py                Prompt the judge for answer and citation quality
├── report.py               Turn saved results into a readable report
├── SELECTION.md            Explain why these 50 questions were chosen
├── data/
│   ├── corpus.json         All 609 original articles
│   ├── MultiHopRAG.json    50 complete, unchanged question records
│   └── manifest.json      Source revision, file hashes, sizes, and counts
└── tests/
    ├── test_run.py         Data, independent execution, and pipeline checks
    ├── test_scoring.py     Retrieval metrics and summary calculations
    └── test_judge.py       Judge inputs, output format, and failures
```

Each question retains **`query`, `answer`, `question_type`, and `evidence_list`**, including the original evidence metadata and facts. There is no selection-manifest format or runtime question-index lookup. The loader numbers questions 1–50 within this local file for run records.

Only article bodies and metadata are ingested. Only each question's `query` goes to the agent. Reference answers and evidence labels remain in the benchmark.

## Run

From the project root:

```sh
.venv/bin/python benchmarking-engine/MultihopRAG_50/run.py
```

This creates an instance, ingests all 609 articles in one batch, and asks 50 questions. It then scores the saved responses, using the model configured in `llm_provider/.env` as the judge. A complete run makes **up to 100 model calls: 50 answers and 50 judgements**. Invalid agent responses are recorded as failures without a judge call. The current blank retrieval method supplies no passages.

Results go to `data/benchmark_runs/MultihopRAG_50-<run-id>/`. **Open `report.md` first:** it starts with overall statistics, then a question overview and per-question answers, metrics, source checks, and judge explanations. Full metadata and retrieved passages are available in expandable details. The CLI prints the report path when the run finishes; interrupted or failed runs also receive a partial report.

The original `run.json`, `ingestion.json`, `responses.jsonl`, `scores.jsonl`, and `summary.json` remain available for detailed inspection. Instance sources and query logs go to `data/instances/<instance-id>/`. Generating the report reads saved results and makes no model calls.

## Scoring

1. **Deterministic retrieval checks:** labelled-source coverage, labelled-fact text coverage, whether every labelled fact was retrieved, and retrieval time. Sources match by URL; duplicate results earn no extra credit. Original article text establishes whether returned passages actually meet across a boundary.
2. **One judge call per valid response:** semantic answer correctness, citation-marker and metadata integrity, whether cited passages support each claim, and how many factual claims have sufficient citation support. The judge receives the exact agent request, response, and reference record. Reference facts cannot substitute for evidence missing from the agent's search results.
3. **Separate results:** `scores.jsonl` keeps per-question scores and judge explanations; `summary.json` reports overall metrics and breakdowns by question type. Retrieval coverage is not applicable to null questions. Invalid responses and failed judgements are explicit; incomplete judging does not produce a completed answer-accuracy result.

Only retrieval time is included as an efficiency metric. Existing agent token and model-time records are not used in scoring. Reference answers and evidence labels enter the judge request only, after the agent's answers have been collected.

## Provenance

Source: **MultiHop-RAG**, Yixuan Tang and Yi Yang, 2024. [Dataset](https://huggingface.co/datasets/yixuantt/MultiHopRAG) · [Repository](https://github.com/yixuantt/MultiHop-RAG) · [Paper](https://arxiv.org/abs/2401.15391).

The source revision is `71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82`; its declared license is [ODC-BY](https://opendatacommons.org/licenses/by/1-0/). The corpus is unchanged. The question file contains our coverage-oriented subset of original records, not an official benchmark split or a representative sample. See [SELECTION.md](SELECTION.md) for the selection logic and limitations.

## Offline checks

```sh
.venv/bin/python -m unittest discover -s benchmarking-engine/MultihopRAG_50/tests -v
```

These checks use simulated model replies and incur no API charges.

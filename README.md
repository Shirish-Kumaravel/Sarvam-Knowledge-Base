# Knowledge agent

A knowledge base that turns documents and a question into **source-backed context**, then uses an LLM to answer with citations.

```text
Documents → Saved instance → Prepared search representations
                                      ↓
Question → Plan evidence needs → Retrieve passages → Answer with citations
```

The default retrieval method combines **BM25 + mLateOn late interaction with one question-planning LLM call**. Questions are independent; there is no answer-guided follow-up search.

- [DESIGN.md](DESIGN.md): scope, architecture, APIs, storage and execution flows.
- [EVAL.md](EVAL.md): benchmark selection, results, ablations and reproduction details.

All commands below run from the repository root.

## 1. Set up for live use

### 1.1 Install the environment

The live default requires an **Apple Silicon Mac with PyTorch MPS support**. It was tested on an **M3 Pro with 18 GB memory**, using **Python 3.14.3**. The current encoder has no CPU/CUDA fallback. SQLite must include FTS5.

Using Python 3.14:

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r llm_provider/requirements.txt -r agent/answering/retrieval/dense_qwen/requirements.txt
```

The second requirements file contains the shared retrieval libraries, including Sentence Transformers, PyTorch and NumPy; installing it does not download Qwen weights. Commands use `.venv/bin/python` explicitly, so activating the environment is optional.

Check the two runtime requirements without loading a model:

```sh
.venv/bin/python - <<'PY'
import sqlite3
import torch

assert torch.backends.mps.is_available(), "The default requires Apple MPS."
with sqlite3.connect(":memory:") as db:
    db.execute("CREATE VIRTUAL TABLE check_fts USING fts5(text)")
print("MPS and SQLite FTS5 are available.")
PY
```

### 1.2 Configure the LLM provider

Create the local settings file; `-n` preserves an existing one:

```sh
cp -n llm_provider/.env.example llm_provider/.env
```

Edit the existing settings in **`llm_provider/.env`**. For a standard OpenAI API account:

```dotenv
MODEL_PROVIDER=openai
MODEL_NAME=YOUR_API_MODEL_NAME
OPENAI_API_KEY=YOUR_API_KEY
MODEL_MAX_OUTPUT_TOKENS=4096
MODEL_TIMEOUT_SECONDS=120
MODEL_REASONING_EFFORT=
```

Replace the placeholders with a model your account can access and its key. Planning, answering and benchmark judging share this provider configuration. The planner sets its own 1,536-output-token cap. Changing the model can change the results.

<details>
<summary>Alternative: use the allocated model gateway</summary>

Use these settings instead of the OpenAI route:

```dotenv
MODEL_PROVIDER=cisco
MODEL_NAME=YOUR_DEPLOYMENT_NAME
AZURE_CLIENT_ID=YOUR_CLIENT_ID
AZURE_CLIENT_SECRET=YOUR_CLIENT_SECRET
AZURE_OPENAI_API_APP_KEY=YOUR_APPLICATION_KEY
AZURE_OPENAI_API_VERSION=2025-01-01-preview
MODEL_MAX_OUTPUT_TOKENS=4096
MODEL_TIMEOUT_SECONDS=120
MODEL_REASONING_EFFORT=
```

Only the selected route's credentials are required. Authentication is handled by the provider adapter on this machine.

</details>

The `.env` file is ignored by Git and read on every call. Its values override shell variables, including blanks. For environment-only configuration, omit the file. [Provider API and configuration](llm_provider/README.md).

Optional small **live** connectivity check:

```sh
.venv/bin/python - <<'PY'
from llm_provider import call_llm

reply = call_llm([{"role": "user", "content": "Reply with exactly OK."}], max_output_tokens=128)
print(reply.text)
print(reply.status)
PY
```

### 1.3 Install the local retrieval model

Download the pinned [mLateOn checkpoint](https://huggingface.co/lightonai/mLateOn/tree/bbd883ae1fadb563056ff73b1061ae8172a3fcda), then copy the supplied hash manifest beside it:

```sh
.venv/bin/hf download lightonai/mLateOn \
  --revision bbd883ae1fadb563056ff73b1061ae8172a3fcda \
  --local-dir data/models/mLateOn \
  --include '*.json' --include '*.safetensors' --include 'README.md'
cp agent/answering/retrieval/late_interaction_mlateon/asset-manifest.json data/models/mLateOn/asset-manifest.json
.venv/bin/python - <<'PY'
from agent.answering.retrieval.late_interaction_mlateon.encoder import _verified_assets

identity = _verified_assets()
print("Verified model files:", len(identity["files_sha256"]))
PY
```

Expect **14 verified files**, including the backbone and **three `*_Dense` projection folders**. Keep the folder layout intact. An existing matching model folder can be reused. The included manifest records the original supplier commit and the matching public upstream revision; they are different identifiers.

Model assets occupy about **1.3 GB**; the benchmark's prepared token-vector payload is about **499 MB**, excluding other files and runtime memory. Weights and generated indexes are ignored by Git. No Qwen embedding weights, local planner or reranker are needed for the default method. Normal preparation/inference loads local files without downloading models.

## 2. Use the interactive agent CLI

For a small first example, create a UTF-8 text file:

```sh
printf 'Project Atlas launched on 14 March 2024.\n' > /tmp/knowledge-agent-example.txt
.venv/bin/python -m agent.cli
```

Press **Enter** to create a new instance, or enter the listed number of an existing instance. The CLI starts in ingest mode. Example interaction:

```text
ingest> /tmp/knowledge-agent-example.txt
ingest> /ask
Preparing...
ask> When did Project Atlas launch?
ask> /ingest
ingest> /exit
```

| Command/input | Behaviour |
| --- | --- |
| File path at `ingest>` | Ingest that file into the selected instance. Paths with spaces may be quoted. |
| `/ask` | Prepare/reuse indexes, showing a spinner, then accept questions. Preparation failure leaves ingest mode active. |
| Question at `ask>` | Plan retrieval, collect evidence and obtain an answer. Uses the configured model API. |
| `/ingest` | Return to ingestion in the same instance. |
| `/exit` | Leave; retain the instance and its logs. |

### Supported ingestion formats

- **`.txt` / `.md`:** the whole file becomes one document; metadata includes its resolved file URL.
- **`.jsonl`:** one object per line, with required `body` and optional `metadata`. No outer JSON array. For example:

```jsonl
{"body":"Project Atlas launched on 14 March 2024.","metadata":{"title":"Launch notes","source":"Project team","url":"https://example.com/atlas"}}
{"body":"The project lead is Maya.","metadata":{"title":"Team notes"}}
```

Enter the **file path**, not its contents, at `ingest>`. Use `\n` inside JSON strings for line breaks. Each submission creates a batch; identical body/metadata reuses the stored document and records the new batch membership. Questions do not include previous questions or answers.

## 3. Use the agent Python API

The same API powers the CLI and benchmark. This example creates a persistent instance and makes a **live** question request:

```python
from agent import create_instance, list_instances, open_instance

instance = create_instance()
instance_id = instance.instance_id
try:
    ingestion = instance.ingest([
        {
            "body": "Project Atlas launched on 14 March 2024.",
            "metadata": {"title": "Launch notes", "url": "https://example.com/atlas"},
        }
    ])
    print("Instance:", instance_id)
    print("Batch:", ingestion["batch"]["batch_id"])

    instance.prepare_search()  # Build once; compatible representations are reused.
    result = instance.ask("When did Project Atlas launch?")
    print(result["answer"])
    print(result["stats"])
    print(result["response_log"])
finally:
    instance.close()

print(list_instances())
reopened = open_instance(instance_id)
print(reopened.document_count)
reopened.close()
```

Additional operations: `instance.ingest_file(path)` reads supported files; `instance.matches_corpus(records)` checks exact source identities without ingestion. Closing a handle does not delete data. Instance creation and ingestion need neither model weights nor API credentials after dependencies are installed.

`ask()` returns raw model text in `answer`, exact `context`/`messages`, planner diagnostics in `retrieval`, execution `stats`, query identity and log location. JSON answer/citation formatting is requested through the prompt; the agent does not parse that text. Returned passages carry original source metadata, document hashes and precise character locations. [Complete API and flow](DESIGN.md#2-architecture-and-code-structure).

## 4. Run a fresh benchmark

Complete the live setup above. The main development benchmark contains **50 locally corrected questions over all 609 MultiHop-RAG articles**; its data is already included.

```sh
# New instance: ingest, prepare, ask all 50 questions, then score.
.venv/bin/python benchmarking-engine/MultihopRAG_50/run.py

# Existing instance: verify its corpus, skip ingestion, prepare/reuse indexes.
.venv/bin/python benchmarking-engine/MultihopRAG_50/run.py --instance INSTANCE_ID
```

Use an ID printed by the CLI or returned by `list_instances()`. The reused instance must contain exactly the benchmark corpus, including metadata. Every invocation creates a new run directory. There is no `--live`, question-limit or rescore option.

The command prints the report path. **Open `report.md` first:** overall metrics, a question-wise table, then individual queries with collapsible reference, retrieved-evidence and response blocks.

```text
data/benchmark_runs/MultihopRAG_50-<run-id>/
├── run.json / preparation.json   Dataset, instance, status and retrieval settings
├── ingestion.json               New-instance runs only
├── responses.jsonl              Raw agent outputs, contexts, traces and statistics
├── scores.jsonl / summary.json  Question scores and overall metrics
└── report.md                    Readable report
```

All answers are collected before scoring. Reference answers and evidence labels stay outside the agent. Source/fact coverage and citation checks are deterministic; answer correctness uses the configured judge, except deterministic abstention/format checks. Failures preserve completed records and a partial report; there are no automatic retries.

<details>
<summary>Benchmark Python API and full question set</summary>

```python
from importlib import import_module

benchmark = import_module("benchmarking-engine.MultihopRAG_50.run")
run = benchmark.run_benchmark()  # Or instance_id="INSTANCE_ID".
print(run["instance_id"], run["run_dir"], run["status"])
```

The full 2,556-question benchmark uses the same corpus and a much larger model-call budget:

```sh
.venv/bin/python benchmarking-engine/MultiHopRAG/run.py --instance INSTANCE_ID
```

Omit `--instance` to create a new instance. Each runner asks its complete packaged question set.

</details>

### Observed runtime and model usage

The saved final 50-question run took **14.3 minutes with indexes already prepared**. The earlier full-corpus mLateOn index build took about **225 seconds**, separately from model download/install. Actual times depend on hardware and the model API.

The final run made **50 planning + 50 answering + 41 judging calls**. It averaged **7.948 seconds retrieval**, **6,916 answering-input tokens**, and **8,001 combined planning/answering-input tokens per question**; judging usage is additional. Embeddings run locally, while generation/judging use API quota. Monetary cost depends on the selected provider/model; no fixed price is assumed. Offline reproduction makes none of these calls.

## 5. Reproduce saved results offline

**Reproduction means rebuilding the published scorecards from the evidence saved during our experiments.** The package contains the agent's original answers, the passages it received, configurations and correctness-judge replies. This lets a reviewer check that those saved outputs produce the reported results.

A **fresh benchmark** runs the agent and models again, producing new answers. **Offline reproduction** scores the previously saved answers and rebuilds the reports, without repeating retrieval or model calls. Answer-correctness decisions reuse the original judge replies, after verifying their question, answer and reference inputs; they are not fresh judgements.

**Requires only Python 3.11+.** The live setup above, credentials, model files and GPU are unnecessary for this command:

```sh
python3 benchmarking-engine/MultihopRAG_50/reproduce.py
```

The command:

1. Verifies the bundled artifacts and pinned evaluation inputs using their hashes, then restores missing original artifacts. Existing files are never overwritten; conflicting content stops the command.
2. Recalculates source/fact coverage and citation diagnostics, combines them with the saved correctness judgements, and checks agreement with the historical results.
3. Writes new overall comparisons and question-wise reports in a separate output directory.

**“24 complete saved runs” means 24 earlier experiments**, each covering the fifty-question development set. It does not launch 24 new agent runs. A separate citation audit covers **26 saved runs**, including one older run and one interrupted run.

Open `comparison.md` in the directory printed by the command:

```text
data/benchmark_runs/MultihopRAG_50-reproduced-<timestamp>/
├── comparison.md                 Overall recalculated comparison
├── reproduction.json             Verification results
├── recomputed/<original-run>/    Rebuilt scores and question-wise reports
└── citation_audit/report.md      Rebuilt citation audit
```

The saved final method scored **48/50**, versus **36/50** for the untuned BM25 + Qwen reference. Latency and token usage remain the original measurements, and original answers are preserved. A clean-checkout replay took **121.5 seconds** on our laptop. [Package and verification details](benchmarking-engine/MultihopRAG_50/reproducibility/README.md).

## 6. Files, tests and troubleshooting

| Location | Contents |
| --- | --- |
| `agent/` | API, CLI, instance management, ingestion, answering and replaceable retrieval methods. |
| `llm_provider/` | Shared generation adapters and local `.env`. |
| `benchmarking-engine/` | Packaged benchmark data, runners, scoring, reports and frozen reproduction evidence. |
| `data/instances/<id>/` | `source.sqlite3`, `instance.json`, derived `retrieval/` indexes and `logs/`. |
| `data/models/` | Local model assets. |
| `data/benchmark_runs/` | Generated benchmark and reproduction outputs. |

Offline tests, after installing the environment:

```sh
.venv/bin/python -m unittest discover -s llm_provider/tests -v
.venv/bin/python -m unittest discover -s agent/tests -v
.venv/bin/python -m unittest discover -s benchmarking-engine/MultihopRAG_50/tests -v
```

These use fake/saved model replies, not live generation requests.

| Problem | Check |
| --- | --- |
| Missing model file or hash mismatch | Complete step 1.3, including the projection folders and manifest. |
| MPS unavailable | Use the supported Mac GPU environment; the default has no automatic CPU fallback. |
| Missing/invalid provider configuration | Edit `llm_provider/.env`; blank file values override shell variables. |
| Benchmark rejects an existing instance | Select a benchmark instance with the exact corpus, or omit `--instance`. |
| Need to inspect a question | Open its saved `response_log`, or the run's `responses.jsonl` and `report.md`. |

Dataset attribution: **Yixuan Tang and Yi Yang, MultiHop-RAG (2024)** — [dataset](https://huggingface.co/datasets/yixuantt/MultiHopRAG), declared ODC-BY licence. [Subset selection](benchmarking-engine/MultihopRAG_50/SELECTION.md) and [label corrections](benchmarking-engine/MultihopRAG_50/AUDIT.md) document our local evaluation data.

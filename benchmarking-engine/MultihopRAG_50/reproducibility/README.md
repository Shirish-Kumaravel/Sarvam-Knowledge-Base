# Reproduce the saved results offline

**Requires Python 3.11+ only.** No dependencies, credentials, model files, GPU, saved instance or network connection are needed.

From the project root:

```sh
python3 benchmarking-engine/MultihopRAG_50/reproduce.py
```

The command can also be called by absolute path from another directory.

## What it rebuilds

1. Verify this archive, the benchmark snapshot and replay code against `manifest.json`.
2. Restore packaged artifacts to their original relative paths under `data/benchmark_runs/`. Existing matching files are reused; conflicting files are never overwritten.
3. Recalculate source coverage, fact coverage, citation integrity and distinct cited-document counts for **24 complete runs** of the current 50-question benchmark.
4. Reuse each original correctness-judge reply only after matching its exact question, agent answer and reference answer. Deterministic abstention/format checks run normally.
5. Verify every historical summary measurement and per-question retrieval/correctness result. A mismatch fails the command.
6. Rebuild the citation audit for **26 saved runs**, including one older run and one interrupted run.

Fresh reports appear in a new directory:

```text
data/benchmark_runs/MultihopRAG_50-reproduced-<timestamp>/
├── comparison.md             Start here: recalculated comparison
├── reproduction.json         Verification results and per-run summaries
├── recomputed/<original-run>/
│   ├── report.md              Rebuilt question-by-question report
│   ├── scores.jsonl           Recalculated scores with cached judge replies
│   └── ...                    Summary and saved request/settings records
└── citation_audit/
    └── report.md             Rebuilt citation audit
```

## What is preserved

`results.tar.gz` contains **452 original artifacts**, about **60 MB compressed / 290 MB restored**, including raw outputs, saved judgements, configurations, reports and research diagnostics. Every member has a recorded hash. Simulated demonstrations and five binary query/candidate-vector caches are excluded; model weights and credentials are not included.

The older scoring revision, interrupted run and retrieval-only/pilot diagnostics remain historical evidence. Their scripts are archived, not executed or relabelled as current full-benchmark results. The manifest identifies the runs eligible for metric replay.

**No inference or retrieval is repeated.** Timings and token usage remain the original measurements. Correctness decisions are cached judgements, not fresh independent evaluations. The known citation defect remains visible; no answer is repaired. This command reproduces the reported experiment evidence, not a fresh model run.

Fresh end-to-end evaluation remains the separate command in the [benchmark guide](../README.md), with its documented model and API requirements.

## Clean-checkout verification

Tested in an isolated clean Git checkout using fresh **Python 3.12.14**, without third-party packages, credentials, models, instances or existing result files. All 24 runs matched their historical measurements, and the rebuilt 26-run citation audit matched its original summaries. **804 cached judge replies** were reused; no model or network calls were made.

The command finished in **121.5 seconds** on our laptop, and Git status remained clean. Runtime will vary by machine. See [the verification record](clean-checkout-verification.json). Six focused replay tests also cover mismatched cached judgements, modified artifacts, unsafe archive paths, missing timing values and non-overwriting restoration.

"""Run MultiHop-RAG questions through the agent, then score the saved responses.

Use all 609 articles and the 50 selected questions from this benchmark's data
directory. Reference labels are used only after answering, by benchmark scoring.
There is no automatic retry or runtime dataset download here.
Supply an existing instance ID to skip ingestion and reuse its source records.
Run from the project root with:
    .venv/bin/python benchmarking-engine/MultihopRAG_50/run.py
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from uuid import uuid4

# Direct script execution starts Python's import path in this benchmark folder.
# Add the project root so this script can use the same agent package as the CLI.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent import create_instance, open_instance

# Relative imports support loading this runner in tests; the direct import
# supports the simple file-based command shown above.
if __package__:
    from .dataset import DATA_DIR, load_dataset, load_references
    from .scoring import score_response, summarize_scores
    from .report import write_report
else:
    from dataset import DATA_DIR, load_dataset, load_references
    from scoring import score_response, summarize_scores
    from report import write_report

BENCHMARK_NAME = "MultihopRAG_50"
RUNS_DIR = PROJECT_ROOT / "data" / "benchmark_runs"


class InstanceSelectionError(ValueError):
    """Describe an unusable instance with a safe, actionable CLI error message."""


def _now() -> str:
    """Use explicit UTC timestamps in saved benchmark records."""
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, value: dict) -> None:
    """Save a readable run or ingestion record without including model credentials."""
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_benchmark(instance_id: str | None = None, *,
                  data_dir: Path = DATA_DIR, runs_dir: Path = RUNS_DIR,
                  instances_dir: Path | None = None) -> dict:
    """Run all questions on a new or existing instance, then score and return run info.

    With no ID, create an instance and ingest this benchmark's source corpus.
    With an ID, require the exact same corpus and perform no ingestion. Both
    paths prepare or reuse the selected search index before asking questions.
    """
    # Validate this benchmark's complete local snapshot before creating data
    # directories, an agent instance, or a paid model request.
    documents, questions, source_manifest = load_dataset(data_dir)
    references = load_references(data_dir)
    if (len(questions) != len(references)
            or any(question["question"] != reference["query"]
                   for question, reference in zip(questions, references))):
        raise ValueError("Benchmark questions and scoring references do not align")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    run_dir = Path(runs_dir).expanduser().resolve() / f"{BENCHMARK_NAME}-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    info = {
        "benchmark": BENCHMARK_NAME,
        "run_id": run_id,
        "run_dir": str(run_dir),
        "status": "running",
        "started_at_utc": _now(),
        "dataset": source_manifest,
        "corpus_document_count": len(documents),
        "question_count": len(questions),
        "question_indices": [question["question_index"] for question in questions],
        "questions_asked": 0,
        "responses_collected": 0,
        "questions_scored": 0,
        "instance_id": instance_id,
        "instance_reused": instance_id is not None,
        "ingestion_batch_id": None,
        "agent_context": "question_and_retrieved_passages",
        "retrieval": None,
    }
    _write_json(run_dir / "run.json", info)
    print(f"Benchmark: {BENCHMARK_NAME}", flush=True)
    print(f"Documents: {len(documents)}; questions: {len(questions)}", flush=True)
    print(f"Run: {run_dir}", flush=True)

    instance = None
    current_question_index = None
    try:
        # The benchmark never opens or modifies the instance's source database.
        # Preparation is an agent operation too: indexing belongs to the
        # selected retrieval method, rather than benchmark-specific code.
        if instance_id is None:
            instance = create_instance(instances_dir=instances_dir)
            info["instance_id"] = instance.instance_id
            _write_json(run_dir / "run.json", info)

            ingestion = instance.ingest(documents)
            info["ingestion_batch_id"] = ingestion["batch"]["batch_id"]
            _write_json(run_dir / "ingestion.json", ingestion)
            _write_json(run_dir / "run.json", info)
            print(f"Ingested: {ingestion['document_count']} documents in "
                  f"{info['ingestion_batch_id']}", flush=True)
        else:
            # Reopening must never fall back to creating or filling an instance.
            # Let the agent compare source content without benchmark-owned SQL.
            try:
                instance = open_instance(instance_id, instances_dir=instances_dir)
            except (OSError, ValueError) as error:
                raise InstanceSelectionError(
                    "Cannot open the requested instance. Check its ID and source-data format."
                ) from error
            if not instance.matches_corpus(documents):
                raise InstanceSelectionError(
                    "The selected instance must contain exactly this benchmark's source documents."
                )
            print(f"Using existing instance: {instance.instance_id}; ingestion skipped.", flush=True)

        # Build the selected representation once before timed questions. Its
        # exact settings and preparation time remain beside the run results.
        preparation = instance.prepare_search()
        info["retrieval"] = preparation
        _write_json(run_dir / "preparation.json", preparation)
        _write_json(run_dir / "run.json", info)
        print(f"Prepared: {preparation.get('method')} search; "
              f"{preparation.get('passage_count')} passages", flush=True)

        with (run_dir / "responses.jsonl").open("w", encoding="utf-8") as responses:
            for position, question in enumerate(questions, 1):
                current_question_index = question["question_index"]
                info["questions_asked"] = position
                print(f"Asking {position}/{len(questions)} (question {current_question_index})...", flush=True)
                # Deliberately pass just the question string. No reference
                # answer, evidence label, or benchmark-specific instruction goes
                # to the agent, and each ask uses a fresh question context.
                result = instance.ask(question["question"])
                response = {**question, "response": result}
                responses.write(json.dumps(response, ensure_ascii=False) + "\n")
                responses.flush()
                info["responses_collected"] += 1
                _write_json(run_dir / "run.json", info)
                print(f"Response: {result['status']}", flush=True)

        # Finish all agent work before any optional correctness-judge request. References never
        # enter an agent call or become part of an instance's question logs.
        instance.close()
        instance = None
        info["status"] = "scoring"
        _write_json(run_dir / "run.json", info)
        scores = []
        _write_json(run_dir / "summary.json", summarize_scores(scores, references))
        with (run_dir / "responses.jsonl").open(encoding="utf-8") as responses, \
                (run_dir / "scores.jsonl").open("w", encoding="utf-8") as score_log:
            for line in responses:
                saved = json.loads(line)
                current_question_index = saved["question_index"]
                reference = references[current_question_index - 1]
                print(f"Scoring {current_question_index}/{len(questions)}...", flush=True)
                score = score_response(saved["question"], saved["response"], reference, documents)
                record = {"question_index": current_question_index,
                          "question": saved["question"], **score}
                score_log.write(json.dumps(record, ensure_ascii=False) + "\n")
                score_log.flush()
                scores.append(record)
                info["questions_scored"] += 1
                _write_json(run_dir / "summary.json", summarize_scores(scores, references))
                _write_json(run_dir / "run.json", info)
                # Preserve deterministic measurements and judge diagnostics,
                # then stop rather than retrying a failed grading request.
                if score["status"] == "judge_error":
                    raise RuntimeError("The scoring judge failed; inspect the saved score record")
        info["status"] = "completed"
    except (Exception, KeyboardInterrupt) as error:
        # Stop on a failed request instead of repeatedly spending against a bad
        # configuration. Earlier responses are already flushed and remain saved.
        info["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        info["error_type"] = type(error).__name__
        if current_question_index is not None:
            info["failed_question_index"] = current_question_index
        raise
    finally:
        if instance is not None:
            instance.close()
        info["finished_at_utc"] = _now()
        _write_json(run_dir / "run.json", info)
        # Render saved results after the final status is known, including a
        # partial report if answering or judging stopped before completion.
        write_report(run_dir, references)
    return info


def main(argv: list[str] | None = None) -> int:
    """Expose the same runner as a CLI with one optional existing-instance ID."""
    parser = argparse.ArgumentParser(
        description=f"Run {BENCHMARK_NAME}, score its answers, and save a report."
    )
    parser.add_argument(
        "--instance", dest="instance_id", metavar="ID",
        help="Reuse an existing instance and skip ingestion; otherwise create a new instance.",
    )
    args = parser.parse_args(argv)
    try:
        info = run_benchmark(instance_id=args.instance_id)
    except InstanceSelectionError as error:
        # These messages are ours, rather than untrusted provider diagnostics.
        print(f"Run failed: {error}")
        return 1
    except KeyboardInterrupt:
        print("Run interrupted. Existing ingestion and response records were retained.")
        return 130
    except Exception as error:
        # Provider diagnostics are recorded by the agent. Avoid printing raw
        # exception bodies, which could come from a third-party model library.
        print(f"Run failed ({type(error).__name__}). Check the printed run directory and instance logs.")
        return 1
    print(f"Finished: {info['responses_collected']} responses saved; {info['questions_scored']} scored.")
    print(f"Report: {Path(info['run_dir']) / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

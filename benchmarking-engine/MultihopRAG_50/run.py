"""Run MultiHop-RAG questions through the agent, then score the saved responses.

Use all 609 articles and the 50 selected public questions from this benchmark's data
directory. Reference labels are used only after answering, by benchmark scoring.
There is no automatic retry or runtime dataset download here.
Run from the project root with:
    .venv/bin/python benchmarking-engine/MultihopRAG_50/run.py
"""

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

from agent import create_instance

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

def _now() -> str:
    """Use explicit UTC timestamps in saved benchmark records."""
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, value: dict) -> None:
    """Save a readable run or ingestion record without including model credentials."""
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_benchmark(*, data_dir: Path = DATA_DIR, runs_dir: Path = RUNS_DIR,
                  instances_dir: Path | None = None) -> dict:
    """Collect every answer before grading with benchmark-only reference information."""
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
        "instance_id": None,
        "ingestion_batch_id": None,
        "agent_context": "question_only",
    }
    _write_json(run_dir / "run.json", info)
    print(f"Benchmark: {BENCHMARK_NAME}", flush=True)
    print(f"Documents: {len(documents)}; questions: {len(questions)}", flush=True)
    print(f"Run: {run_dir}", flush=True)

    instance = None
    current_question_index = None
    try:
        # The benchmark never opens or modifies the instance's source database.
        # Its only agent operations are creation, ingestion, asking, and closing.
        instance = create_instance(instances_dir=instances_dir)
        info["instance_id"] = instance.instance_id
        _write_json(run_dir / "run.json", info)

        ingestion = instance.ingest(documents)
        info["ingestion_batch_id"] = ingestion["batch"]["batch_id"]
        _write_json(run_dir / "ingestion.json", ingestion)
        _write_json(run_dir / "run.json", info)
        print(f"Ingested: {ingestion['document_count']} documents in {info['ingestion_batch_id']}", flush=True)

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

        # Finish all agent work before any judge request. References never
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


def main() -> int:
    """Expose one simple command, using the model configuration already owned by the agent."""
    try:
        info = run_benchmark()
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

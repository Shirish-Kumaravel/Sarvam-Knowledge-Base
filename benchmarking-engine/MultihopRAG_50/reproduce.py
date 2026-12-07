"""Rebuild saved evaluation results offline using Python 3.11+ and no dependencies.

Run from any directory:
    python3 /path/to/benchmarking-engine/MultihopRAG_50/reproduce.py

The bundled answers and cached correctness judgements are immutable inputs.
Coverage and citation diagnostics are recalculated by the existing scorer;
retrieval timings and token usage remain the measurements from the saved runs.
"""

from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from unittest.mock import patch

if __package__:
    from . import citation_audit, dataset, judge, report, scoring
else:
    import citation_audit
    import dataset
    import judge
    import report
    import scoring


BENCHMARK_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BENCHMARK_DIR.parents[1]
PACKAGE_DIR = BENCHMARK_DIR / "reproducibility"


def _read(path: Path, *, lines: bool = False):
    """Read complete packaged records; malformed inputs fail instead of being skipped."""
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()] if lines else json.loads(text)


def _write(path: Path, value) -> None:
    """Save a newly derived record without writing to any original run directory."""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _digest(path: Path) -> str:
    """Identify exact input bytes without loading a complete archive into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _forbid_network(*args, **kwargs):
    """Fail closed if a future replay change accidentally attempts a network request."""
    raise RuntimeError("Offline reproduction cannot make network or model calls")


def _verify_package(package_dir: Path, manifest: dict) -> None:
    """Verify the archive, pinned dataset and code used for this offline calculation."""
    archive = package_dir / manifest["archive"]["file"]
    if _digest(archive) != manifest["archive"]["sha256"]:
        raise ValueError("The saved-results archive does not match its manifest")
    for relative, expected in manifest["replay_inputs"].items():
        path = PROJECT_ROOT / relative
        if _digest(path) != expected:
            raise ValueError(f"Replay code or dataset changed: {relative}")


def _extract(package_dir: Path, manifest: dict, destination: Path) -> None:
    """Extract only the manifest's regular files, verifying every original byte hash."""
    expected = manifest["files"]
    seen = set()
    with tarfile.open(package_dir / manifest["archive"]["file"], "r:gz") as archive:
        for member in archive:
            relative = PurePosixPath(member.name)
            if (not member.isfile() or relative.is_absolute() or ".." in relative.parts
                    or member.name not in expected or member.name in seen):
                raise ValueError("The archive contains an unexpected or unsafe file")
            record = expected[member.name]
            if member.size != record["bytes"]:
                raise ValueError(f"Unexpected archived file size: {member.name}")
            path = destination.joinpath(*relative.parts)
            if not path.resolve().is_relative_to(destination.resolve()):
                raise ValueError("An extraction path escapes the saved-results directory")
            if path.exists():
                if path.is_symlink() or path.stat().st_size != record["bytes"] or _digest(path) != record["sha256"]:
                    raise ValueError(f"Refusing to overwrite conflicting saved results: {member.name}")
                seen.add(member.name)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, path.open("xb") as target:
                shutil.copyfileobj(source, target)
            if _digest(path) != record["sha256"]:
                raise ValueError(f"Archived input failed verification: {member.name}")
            seen.add(member.name)
    if seen != set(expected):
        raise ValueError("The saved-results archive is incomplete")


def _assert_equal(actual, expected, label: str) -> None:
    """Compare historical reported measurements with narrowly tolerated float rounding."""
    if type(expected) is float and type(actual) in (int, float):
        equal = math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12)
    else:
        equal = actual == expected
    if not equal:
        raise ValueError(f"Reproduced measurement differs: {label}: {actual!r} != {expected!r}")


def _verify_summary(actual: dict, expected: dict, prefix: str = "") -> None:
    """Check every historical summary value while allowing newly added diagnostics."""
    for key, value in expected.items():
        label = f"{prefix}.{key}" if prefix else key
        if key not in actual:
            raise ValueError(f"Historical summary field is not reproduced: {label}")
        if isinstance(value, dict):
            _verify_summary(actual[key], value, label)
        else:
            _assert_equal(actual[key], value, label)


def _cached_judge(saved: dict, question: str, answer: str, expected: str) -> dict:
    """Bind a cached judge reply to its exact question, answer and reference inputs."""
    cached = saved["judge"]
    if cached.get("status") != "completed":
        raise ValueError("A required cached correctness judgement is missing")
    payload = json.loads(cached["messages"][-1]["content"])
    if payload != {"question": question, "agent_answer": answer, "reference_answer": expected}:
        raise ValueError("The cached judge reply belongs to different inputs")
    decision = judge._validate_result(json.loads(cached["raw_response"]))
    if decision != cached["result"] or decision["answer_correct"] != saved["answer_correct"]:
        raise ValueError("The cached judge reply and saved decision do not agree")
    return deepcopy(cached)


def _replay_run(source: Path, destination: Path, documents: list[dict], references: list[dict]) -> dict:
    """Recalculate a complete run and check its decisions and published summary."""
    info = _read(source / "run.json")
    responses = _read(source / "responses.jsonl", lines=True)
    historical = _read(source / "scores.jsonl", lines=True)
    saved_scores = {row["question_index"]: row for row in historical}
    indices = [row["question_index"] for row in responses]
    if (info["status"] != "completed" or len(indices) != len(references)
            or set(indices) != set(range(1, len(references) + 1))
            or len(saved_scores) != len(historical) or set(saved_scores) != set(indices)):
        raise ValueError("Offline scoring requires one saved response and score per question")
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("responses.jsonl", "preparation.json", "model_settings.json"):
        if (source / name).is_file():
            shutil.copyfile(source / name, destination / name)
    scores = []
    cached_judgements = 0
    for row in responses:
        index = row["question_index"]
        reference = references[index - 1]
        saved = saved_scores[index]
        if (saved["inputs"]["reference"] != reference
                or saved["inputs"]["agent_response"] != {
                    "status": row["response"].get("status"), "answer": row["response"].get("answer")}):
            raise ValueError("Saved scoring inputs do not match the frozen response/reference")

        def cached(question, answer, expected):
            """Supply the original decision only when the scorer requests a judgement."""
            nonlocal cached_judgements
            cached_judgements += 1
            return _cached_judge(saved, question, answer, expected)

        with patch.object(scoring, "judge_response", cached):
            score = scoring.score_response(row["question"], row["response"], reference, documents)
        for field in ("answer_correct", "status", "response_format_valid", "abstained", "retrieval"):
            _assert_equal(score[field], saved[field], f"Q{index}.{field}")
        for field in ("rate", "citation_count", "valid_citation_count"):
            _assert_equal(score["citation_integrity"][field], saved["citation_integrity"][field],
                          f"Q{index}.citation_integrity.{field}")
        scores.append({"question_index": index, "question": row["question"], **score})
    summary = scoring.summarize_scores(scores, references)
    _verify_summary(summary, _read(source / "summary.json"))
    info.update(measurement="offline_reproduction", reproduced_from=source.name,
                run_dir=str(destination), benchmark="Offline reproduction: " + info["benchmark"])
    _write(destination / "run.json", info)
    _write(destination / "summary.json", summary)
    with (destination / "scores.jsonl").open("w", encoding="utf-8") as stream:
        for score in scores:
            stream.write(json.dumps(score, ensure_ascii=False) + "\n")
    report.write_report(destination, references)
    return {"source_run": str(source), "method": info["retrieval"]["method"],
            "cached_judgements": cached_judgements, "summary": summary["overall"]}


def _measurement(value, specification: str, suffix: str = "") -> str:
    """Preserve missing timings or usage as N/A instead of inventing a measured zero."""
    return "N/A" if value is None else format(value, specification) + suffix


def _comparison(path: Path, results: list[dict]) -> None:
    """Generate a readable comparison from newly calculated summaries, not copied tables."""
    lines = ["# Reproduced saved results", "",
             "All values below were rebuilt from packaged answers and cached correctness decisions. "
             "Retrieval time and answering input usage are the original measurements, not new runs. "
             "Repeated methods are separate saved trials or answer replays.", "",
             "| Method / saved run | Correct | Source coverage | Fact coverage | Retrieval | Answering input | Citing ≥2 articles |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for result in results:
        group = result["summary"]
        retrieval = group["retrieval"]
        cited = group["cited_documents"]
        # Report paths use the same source-relative layout under recomputed/.
        label = result["method"].replace("|", "\\|")
        link = result["report"]
        usage = group["input_tokens"]["mean"]
        lines.append(f"| [{label}]({link}) | {group['correct_answer_count']}/{group['question_count']} "
                     f"| {_measurement(retrieval['source_coverage'], '.2%')} "
                     f"| {_measurement(retrieval['fact_coverage'], '.2%')} "
                     f"| {_measurement(retrieval['mean_retrieval_elapsed_seconds'], '.3f', ' s')} "
                     f"| {_measurement(usage, ',.2f')} "
                     f"| {cited['at_least_two_count']}/{cited['assessed_answer_count']} |")
    lines += ["", "Coverage averages the 42 answerable questions; correctness includes all 50, "
              "including eight expected abstentions. Article counts use valid, used citations; "
              "they do not establish semantic claim support. Planning usage is stored separately "
              "in the saved final-method responses.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def _audit_citations(root: Path, output: Path, manifest: dict, documents: list[dict]) -> None:
    """Rebuild the citation audit only for the frozen runs, including historical/partial ones."""
    records, runs = [], []
    for relative in manifest["audit_runs"]:
        source = root / relative
        info = _read(source / "run.json")
        rows = [citation_audit.audit_response(row, documents)
                for row in _read(source / "responses.jsonl", lines=True)]
        records.extend({"source_run": relative, **row} for row in rows)
        runs.append({"source_run": relative, "source_status": info.get("status", "unknown"),
                     "method": (info.get("retrieval") or {}).get("method", "not recorded"),
                     "summary": citation_audit._summarize(rows)})
    output.mkdir()
    audit = {"measurement": "offline_reproduced_citation_audit", "runs": runs,
             "excluded": manifest["excluded_runs"], "model_calls": 0, "benchmark_reruns": 0}
    _write(output / "audit.json", audit)
    with (output / "questions.jsonl").open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    _write(output / "preservation.json", {"original_files_unchanged": True,
                                         "files_checked": len(manifest["files"]), "files": manifest["files"]})
    citation_audit._write_report(output, audit, records, source_root=root)


def reproduce(package_dir: Path = PACKAGE_DIR, output_root: Path | None = None) -> Path:
    """Verify inputs, replay compatible runs, rebuild the citation audit and write new reports."""
    package_dir = Path(package_dir)
    manifest = _read(package_dir / "manifest.json")
    _verify_package(package_dir, manifest)
    documents, _, _ = dataset.load_dataset()
    references = dataset.load_references()
    root = PROJECT_ROOT / "data/benchmark_runs" if output_root is None else Path(output_root)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = root / f"MultihopRAG_50-reproduced-{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    results = []
    with ExitStack() as guards:
        for name in ("socket.socket.connect", "socket.socket.connect_ex", "socket.create_connection"):
            guards.enter_context(patch(name, _forbid_network))
        guards.enter_context(patch.dict("sys.modules", {"llm_provider": None, "agent": None}))
        _extract(package_dir, manifest, root)
        for number, relative in enumerate(manifest["replay_runs"], 1):
            print(f"Rebuilding saved results {number}/{len(manifest['replay_runs'])}: {relative}", flush=True)
            result = _replay_run(root / relative, output / "recomputed" / relative,
                                 documents, references)
            result["source_run"] = relative
            result["report"] = f"recomputed/{relative}/report.md"
            results.append(result)
        _audit_citations(root, output / "citation_audit", manifest, documents)
        for relative, expected in manifest["files"].items():
            if _digest(root / relative) != expected["sha256"]:
                raise ValueError(f"A frozen result changed during reproduction: {relative}")
    _comparison(output / "comparison.md", results)
    _write(output / "reproduction.json", {
        "status": "completed", "model_calls": 0, "benchmark_reruns": 0,
        "replayed_run_count": len(results), "cached_judgements": sum(r["cached_judgements"] for r in results),
        "historical_measurements_match": True, "results": results,
        "citation_audit": "citation_audit/report.md", "original_artifacts_unchanged": True,
        "archive_sha256": manifest["archive"]["sha256"]})
    print(f"Reproduced {len(results)} saved runs. No model calls or benchmark reruns.")
    print(f"Comparison: {output / 'comparison.md'}")
    return output


if __name__ == "__main__":
    reproduce()

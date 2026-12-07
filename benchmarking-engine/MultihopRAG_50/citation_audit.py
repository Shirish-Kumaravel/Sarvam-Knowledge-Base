"""Audit saved answers with the existing citation checker, without running models.

Run from the project root with:
    .venv/bin/python benchmarking-engine/MultihopRAG_50/citation_audit.py

Only saved responses, their run metadata and the pinned source corpus are read.
New audit artifacts go into a separate directory; historical results stay intact.
"""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

if __package__:
    from .dataset import load_dataset
    from .scoring import _citation_integrity, _parse_response, _passages
else:
    from dataset import load_dataset
    from scoring import _citation_integrity, _parse_response, _passages


RUNS_DIR = Path(__file__).resolve().parents[2] / "data/benchmark_runs"


def _read_json(path: Path) -> dict:
    """Read a saved JSON object without invoking the agent or scorer's judge."""
    return json.loads(path.read_text(encoding="utf-8"))


def _fingerprint(path: Path) -> dict:
    """Record original result bytes so the audit can demonstrate their preservation."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"sha256": digest, "bytes": path.stat().st_size}


def audit_response(saved: dict, documents: list[dict]) -> dict:
    """Check one saved answer, retaining invalid output as unknown document count.

    Reuse the scorer's exact JSON parser, context reader and citation checker.
    Do not call score_response: that operation may request a new correctness judge.
    """
    record = {"question_index": saved.get("question_index"),
              "question": saved.get("question"), "status": "invalid_response",
              "abstained": None, "distinct_cited_document_count": None,
              "citation_integrity": None, "issues": []}
    try:
        response = saved["response"]
        parsed = _parse_response(response)
        passages = _passages(response)
        integrity = _citation_integrity(parsed, passages, documents)
    except (KeyError, TypeError, ValueError, RecursionError) as error:
        # Do not repair a malformed historical answer or turn unknown into zero.
        record["issues"] = [f"Unassessable saved response ({type(error).__name__})."]
        return record
    issues = [f"{check['marker']}: {check['reason']}"
              for check in integrity["checks"] if not check["valid"]]
    if parsed["answer"] is not None and not integrity["citation_count"]:
        issues.append(integrity["reason"])
    return {**record, "status": "assessed", "abstained": parsed["answer"] is None,
            "distinct_cited_document_count": integrity["distinct_cited_document_count"],
            "citation_integrity": integrity, "issues": issues}


def _summarize(rows: list[dict]) -> dict:
    """Separate non-abstaining answers, abstentions and unassessable saved output."""
    answers = [row for row in rows if row["status"] == "assessed" and row["abstained"] is False]
    counts = Counter(row["distinct_cited_document_count"] for row in answers)
    return {"saved_response_count": len(rows), "assessed_answer_count": len(answers),
            "abstention_count": sum(row["abstained"] is True for row in rows),
            "unassessable_response_count": sum(row["status"] != "assessed" for row in rows),
            "answers_citing_at_least_two_documents": sum(n for count, n in counts.items() if count >= 2),
            "answers_with_all_citations_valid": sum(row["citation_integrity"]["rate"] == 1 for row in answers),
            "responses_with_citation_issues": sum(bool(row["issues"]) for row in rows
                                                  if row["status"] == "assessed"),
            "distinct_document_distribution": dict(sorted(counts.items()))}


def _cell(value) -> str:
    """Keep source labels and diagnostic text inside their Markdown table cells."""
    return str(value).replace("|", "\\|").replace("\n", " ")


def _write_report(output: Path, result: dict, records: list[dict], *, source_root: Path | None = None) -> None:
    """Put the run overview first, then collapsible question-level audit tables."""
    lines = ["# Saved-answer citation audit", "",
             "**Offline analysis only. No model calls, retrieval calls, benchmark reruns or answer repairs.**", "",
             "Count unique article URLs among citations that are used in the answer and match a verified "
             "retrieved passage. Several passages or versions of one article count once. "
             "Abstentions are separate; malformed responses have an unknown count. "
             "Citation validity and document diversity do not establish semantic claim support.", "",
             f"Audited **{len(result['runs'])} saved runs**. Historical answer-accuracy, coverage and timing "
             "results are unchanged. Runs may use different question revisions or contain fresh answer "
             "replays; this table is a structural audit, not a new performance leaderboard.", "",
             "| Saved run / retrieval method | Status | Responses | Answers | Abstentions | Unknown | Answers citing ≥2 articles | All citations valid |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for number, run in enumerate(result["runs"], 1):
        summary = run["summary"]
        total = summary["assessed_answer_count"]
        lines.append("| " + " | ".join(map(_cell, [
            f"[{number} · {run['method']}](#run-{number})", run["source_status"],
            summary["saved_response_count"], total, summary["abstention_count"],
            summary["unassessable_response_count"],
            f"{summary['answers_citing_at_least_two_documents']}/{total}",
            f"{summary['answers_with_all_citations_valid']}/{total}"])) + " |")
    lines += ["", "The last two columns include assessed non-abstaining answers only. "
              "An answer can cite two valid articles while also containing an invalid citation. "
              "Interrupted runs describe only their saved responses.", "", "## Question-level checks", ""]
    by_run = {}
    for record in records:
        by_run.setdefault(record["source_run"], []).append(record)
    for number, run in enumerate(result["runs"], 1):
        source = run["source_run"]
        source_link = Path(os.path.relpath((source_root or output.parent) / source, output)).as_posix()
        lines += [f'<a id="run-{number}"></a>', "<details>",
                  f"<summary>{number} · {_cell(run['method'])} — {_cell(run['source_status'])}</summary>", "",
                  f"**Source run:** `{source}`", "",
                  f"[Original run record]({source_link}/run.json) · [Original responses]({source_link}/responses.jsonl)", "",
                  "| Question | Response | Valid cited articles | Citation integrity | Issues |",
                  "| --- | --- | ---: | ---: | --- |"]
        for row in by_run[run["source_run"]]:
            integrity = row["citation_integrity"]
            rate = integrity["rate"] if integrity else None
            label = ("Unassessable" if row["status"] != "assessed" else
                     "Abstention" if row["abstained"] else "Answer")
            lines.append("| " + " | ".join(map(_cell, [row["question_index"], label,
                "N/A" if row["distinct_cited_document_count"] is None else row["distinct_cited_document_count"],
                "N/A" if rate is None else f"{rate:.1%}", "; ".join(row["issues"]) or "—"])) + " |")
        lines += ["", "</details>", ""]
    lines += ["## Scope and preservation", "",
              "Simulated demonstrations and incompatible/unidentified corpora are excluded. "
              "Every discovered response file is listed as audited or excluded in [audit.json](audit.json). "
              "Full question-level checks are in [questions.jsonl](questions.jsonl). "
              "Hashes in [preservation.json](preservation.json) confirm original result files were unchanged.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def audit_saved_runs(runs_dir: Path = RUNS_DIR) -> dict:
    """Audit matching saved runs into a new folder, preserving every original artifact."""
    runs_dir = Path(runs_dir).resolve()
    documents, _, manifest = load_dataset()
    corpus_hash = manifest["files"]["corpus.json"]["sha256"]
    sources, excluded = [], []
    for path in sorted(runs_dir.rglob("responses.jsonl")):
        directory = path.parent
        relative = str(directory.relative_to(runs_dir))
        info_path = directory / "run.json"
        if not info_path.is_file():
            excluded.append({"source_run": relative, "reason": "Missing run metadata."})
            continue
        info = _read_json(info_path)
        simulation = info.get("simulation") or {}
        if info.get("measurement") == "scorer_simulation" or any(value is True for value in simulation.values()):
            excluded.append({"source_run": relative, "reason": "Simulated demonstration."})
            continue
        saved_hash = info.get("dataset", {}).get("files", {}).get("corpus.json", {}).get("sha256")
        if saved_hash != corpus_hash:
            excluded.append({"source_run": relative, "reason": "Corpus fingerprint differs or is missing."})
            continue
        sources.append((directory, relative, info))

    # Snapshot before writing anything. Source run files are never rewritten,
    # including reports and cached correctness judgements embedded in scores.
    protected = {}
    for directory, _, _ in sources:
        for path in directory.iterdir():
            if path.is_file():
                protected[str(path.relative_to(runs_dir))] = _fingerprint(path)
    records, runs = [], []
    for directory, relative, info in sources:
        rows = []
        with (directory / "responses.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    rows.append(audit_response(json.loads(line), documents))
        method = (info.get("retrieval") or {}).get("method", "not recorded")
        runs.append({"source_run": relative, "source_status": info.get("status", "unknown"),
                     "method": method, "summary": _summarize(rows)})
        records.extend({"source_run": relative, **row} for row in rows)

    changed = [name for name, before in protected.items()
               if not (runs_dir / name).is_file() or _fingerprint(runs_dir / name) != before]
    if changed:
        raise RuntimeError("Original saved results changed during the citation audit")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = runs_dir / f"MultihopRAG_50-citation-audit-{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    result = {"measurement": "saved_answer_citation_audit", "output_dir": str(output),
              "corpus_sha256": corpus_hash, "model_calls": 0, "benchmark_reruns": 0,
              "runs": runs, "excluded": excluded}
    (output / "audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (output / "questions.jsonl").open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    preservation = {"original_files_unchanged": True, "files_checked": len(protected),
                    "files": protected}
    (output / "preservation.json").write_text(json.dumps(preservation, indent=2) + "\n", encoding="utf-8")
    _write_report(output, result, records)
    return result


def main() -> None:
    """Expose one offline audit command without adding benchmark-runner options."""
    result = audit_saved_runs()
    print(f"Audited {len(result['runs'])} saved runs; no model calls or benchmark reruns.")
    print(f"Report: {Path(result['output_dir']) / 'report.md'}")


if __name__ == "__main__":
    main()

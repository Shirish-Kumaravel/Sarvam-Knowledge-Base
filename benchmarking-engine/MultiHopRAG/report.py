"""Render saved scoring measurements and answering input-token usage as Markdown.

Overall statistics come first. Every question then shows the scorer's inputs
before its results. This module never scores evidence or calls an LLM; it only
formats saved records. Settings and provenance remain in the saved run files.
"""

import hashlib
import html
import json
import math
from pathlib import Path
import re


def _mapping(value) -> dict:
    """Treat missing optional records as unavailable rather than inventing values."""
    return value if isinstance(value, dict) else {}


def _read(path: Path, *, lines: bool = False):
    """Read available records, retaining complete lines from an interrupted run."""
    if not path.exists():
        return [] if lines else {}
    text = path.read_text(encoding="utf-8")
    if not lines:
        try:
            return _mapping(json.loads(text))
        except ValueError:
            return {}
    records = []
    for line in text.splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            records.append(value)
    return records


def _text(value) -> str:
    """Escape supplied text so it cannot create HTML or Markdown structure."""
    escaped = html.escape(str(value), quote=False)
    return re.sub(r"([\\`*_[\]#|])", r"\\\1", escaped)


def _table(headers: tuple, rows: list) -> list[str]:
    """Render comparison rows without allowing embedded text to add table cells."""
    def cell(value):
        """Keep a supplied value within one Markdown table cell."""
        return _text(value).replace("\\|", "&#124;").replace("\r", "").replace("\n", "<br>")
    return ["| " + " | ".join(cell(value) for value in headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *["| " + " | ".join(cell(value) for value in row) + " |" for row in rows], ""]


def _block(value, language: str = "") -> list[str]:
    """Preserve complete text or JSON inside a fence that its contents cannot close."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    longest = max((len(match.group()) for match in re.finditer(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return [fence + language, text, fence, ""]


def _details(title: str, content: list[str]) -> list[str]:
    """Hide long exact inputs behind a readable, escaped expansion label."""
    return ["<details>", "<summary>" + html.escape(title) + "</summary>", "", *content, "</details>", ""]


def _number(value) -> bool:
    """Accept real saved measurements without interpreting booleans as numbers."""
    return type(value) in (int, float) and math.isfinite(value)


def _count(value) -> str:
    """Keep an unavailable count distinct from a measured zero."""
    return str(value) if type(value) is int and value >= 0 else "N/A"


def _percent(value) -> str:
    """Display an existing fractional measurement as a percentage."""
    return f"{value * 100:.1f}%" if _number(value) else "N/A"


def _milliseconds(value) -> str:
    """Display only the recorded retrieval duration in milliseconds."""
    return f"{value * 1000:,.1f} ms" if _number(value) else "N/A"


def _average_tokens(value) -> str:
    """Display a saved token average without inventing missing historical usage."""
    return f"{value:,.1f}" if _number(value) and value >= 0 else "N/A"


def _decision(value) -> str:
    """Leave an unknown answer judgement visibly ungraded."""
    return "Correct" if value is True else "Incorrect" if value is False else "Not graded"


def _ratio(record: dict, numerator: str, denominator: str) -> str:
    """Present the measured numerator and denominator alongside a percentage."""
    values = (_count(record.get(numerator)), _count(record.get(denominator)))
    return " / ".join(values) if "N/A" not in values else "—"


def _verify_reference_snapshot(info: dict, references: list[dict]) -> None:
    """Prevent later question or evidence edits from rewriting a historical report."""
    files = _mapping(_mapping(info.get("dataset")).get("files"))
    expected = _mapping(files.get("MultiHopRAG.json")).get("sha256")
    if expected:
        # Public and selected files need not share JSON whitespace. Prefer
        # the actual packaged bytes, then compare the supplied records too.
        packaged = Path(__file__).resolve().parent / "data" / "MultiHopRAG.json"
        if packaged.exists():
            content = packaged.read_bytes()
            if hashlib.sha256(content).hexdigest() == expected and json.loads(content) == references:
                return
        # Original selected-run references can be reconstructed from repair
        # records after the active data changed; their byte format is known.
        content = (json.dumps(references, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError("Reference snapshot differs from the saved run; use its original questions and evidence labels")


def _check_score_format(scores: list[dict]) -> None:
    """Keep historical scoring intact instead of relabelling old metrics as new ones."""
    if any(any(key in score for key in ("synthesis", "citations", "locations"))
           or "evidence_text_coverage" in _mapping(score.get("retrieval")) for score in scores):
        raise ValueError("Saved scores use the historical scoring format; retain their existing report rather than relabelling them")


def _questions(info: dict, references: list[dict], responses: list[dict], scores: list[dict]) -> list[dict]:
    """Preserve scheduled order, preferring exact questions over positional reference guesses."""
    indices = info.get("question_indices")
    if not isinstance(indices, list):
        indices = list(dict.fromkeys(item.get("question_index") for item in [*responses, *scores]
                                    if item.get("question_index") is not None))
        if not indices:
            indices = list(range(1, info.get("question_count", len(references)) + 1))
    rows = []
    for position, index in enumerate(indices):
        response = next((item for item in responses if item.get("question_index") == index), {})
        score = next((item for item in scores if item.get("question_index") == index), {})
        inputs = _mapping(score.get("inputs"))
        query = inputs.get("question") or score.get("question") or response.get("question")
        reference = _mapping(inputs.get("reference"))
        if not reference and query:
            reference = next((item for item in references if item.get("query") == query), {})
        elif not reference and type(index) is int and 1 <= index <= len(references):
            reference = references[index - 1]
        elif not reference and position < len(references):
            reference = references[position]
        query = query or reference.get("query")
        rows.append({"index": index, "query": query, "reference": reference,
                     "response": _mapping(response.get("response")), "score": score, "inputs": inputs})
    return rows


def _overview(overall: dict) -> list[str]:
    """Render saved quality, efficiency and citation diagnostics without recomputation."""
    retrieval = _mapping(overall.get("retrieval"))
    integrity = _mapping(overall.get("citation_integrity"))
    cited = _mapping(overall.get("cited_documents"))
    usage = _mapping(overall.get("input_tokens"))
    return _table(("Metric", "Result", "Included measurements"), [
        ("Retrieval time", _milliseconds(retrieval.get("mean_retrieval_elapsed_seconds")),
         _count(retrieval.get("timed_question_count")) + " questions; excludes initial preparation, answering and judging"),
        ("Average input tokens", _average_tokens(usage.get("mean")),
         _count(usage.get("measured_question_count")) + " answering calls; excludes judge calls"),
        ("Source coverage", _percent(retrieval.get("source_coverage")),
         "Mean per question; " + _count(retrieval.get("evidence_question_count")) + " answerable questions measured"),
        ("Fact coverage", _percent(retrieval.get("fact_coverage")),
         "Mean per question; " + _count(retrieval.get("evidence_question_count")) + " answerable questions measured"),
        ("Citation integrity", _percent(integrity.get("rate")),
         "Mean per question; " + _count(integrity.get("assessed_question_count")) + " applicable responses"),
        ("Distinct cited documents", _average_tokens(cited.get("mean")),
         "Mean per non-abstaining answer; " + _count(cited.get("assessed_answer_count")) + " measured"),
        ("Answers citing at least two documents", _ratio(cited, "at_least_two_count", "assessed_answer_count"),
         "Valid, used citations; document diversity does not establish claim support"),
        ("Answer accuracy", _percent(overall.get("answer_accuracy")),
         _ratio(overall, "correct_answer_count", "question_count") + " correct; includes null questions"),
    ])


def _scoring(score: dict) -> list[str]:
    """Display the stored metrics, answering input tokens, counts and status."""
    retrieval = _mapping(score.get("retrieval"))
    integrity = _mapping(score.get("citation_integrity"))
    return [*_table(("Metric", "Result", "Count"), [
        ("Retrieval time", _milliseconds(retrieval.get("retrieval_elapsed_seconds")), "—"),
        ("Input tokens", _count(score.get("input_tokens")), "—"),
        ("Source coverage", _percent(retrieval.get("source_coverage")),
         _ratio(retrieval, "retrieved_expected_source_count", "expected_source_count")),
        ("Fact coverage", _percent(retrieval.get("fact_coverage")),
         _ratio(retrieval, "retrieved_expected_fact_count", "expected_fact_count")),
        ("Citation integrity", _percent(integrity.get("rate")),
         _ratio(integrity, "valid_citation_count", "citation_count")),
        ("Distinct cited documents", _count(integrity.get("distinct_cited_document_count")),
         "Unique articles with valid, used citations"),
        ("Answer correctness", _decision(score.get("answer_correct")), "—"),
    ]), "**Status:** " + _text(score.get("status", "not_scored")), ""]


def _readable_agent_response(agent):
    """Expand a JSON response string for display, leaving saved inputs untouched."""
    if not isinstance(agent, dict):
        return agent
    display = dict(agent)
    raw = agent.get("answer")
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            json.dumps(parsed, allow_nan=False)
        except (TypeError, ValueError, RecursionError):
            return display
        if isinstance(parsed, dict):
            display["answer"] = parsed
    return display


def _question_results(rows: list[dict]) -> list[str]:
    """List the saved metrics and input usage for each question in report order."""
    values = []
    for row in rows:
        score = row["score"]
        retrieval = _mapping(score.get("retrieval"))
        integrity = _mapping(score.get("citation_integrity"))
        values.append((f"Question {row['index']}",
                       _milliseconds(retrieval.get("retrieval_elapsed_seconds")),
                       _count(score.get("input_tokens")),
                       _percent(retrieval.get("source_coverage")),
                       _percent(retrieval.get("fact_coverage")),
                       _percent(integrity.get("rate")),
                       _count(integrity.get("distinct_cited_document_count")),
                       _decision(score.get("answer_correct"))))
    return _table(("Question", "Retrieval time", "Input tokens", "Source coverage", "Fact coverage",
                   "Citation integrity", "Cited documents", "Answer correctness"), values)


def _question_detail(row: dict) -> list[str]:
    """Show the query, three raw collapsible input blocks, then the scores."""
    inputs = row["inputs"]
    agent = inputs.get("agent_response")
    if not isinstance(agent, dict):
        # Pending scoring can still expose the response already saved by the runner.
        saved = row["response"]
        agent = {key: saved.get(key) for key in ("status", "answer")} if saved else None
    retrieval = inputs.get("retrieval")
    if not isinstance(retrieval, dict):
        saved = row["response"]
        context = saved.get("context", [])
        passages = next((entry.get("results", []) for entry in context
                         if isinstance(entry, dict) and entry.get("role") == "search"), [])
        retrieval = {"passages": passages,
                     "elapsed_seconds": _mapping(saved.get("stats")).get("retrieval_elapsed_seconds")}
    return ["---", "", f"## Question {_text(row['index'])}", "", "### Query", "",
            *_block(row["query"]),
            *_details("Benchmark solution", _block(row["reference"], "json")),
            *_details("Retrieved info", _block(retrieval, "json")),
            *_details("Agent response", _block(_readable_agent_response(agent), "json")),
            "### Scoring", "", *_scoring(row["score"])]


def write_report(run_dir: Path, references: list[dict]) -> Path:
    """Write only report.md from saved inputs, scoring measurements, and usage."""
    run_dir = Path(run_dir)
    info = _read(run_dir / "run.json")
    _verify_reference_snapshot(info, references)
    scores = _read(run_dir / "scores.jsonl", lines=True)
    _check_score_format(scores)
    responses = _read(run_dir / "responses.jsonl", lines=True)
    summary = _read(run_dir / "summary.json")
    overall = _mapping(summary.get("overall", summary))
    rows = _questions(info, references, responses, scores)
    status = str(info.get("status", "unknown"))
    title = str(info.get("benchmark", "Benchmark"))
    simulation = _mapping(info.get("simulation"))
    simulated = info.get("measurement") == "scorer_simulation" or any(value is True for value in simulation.values())
    if simulated and "simulat" not in title.lower():
        title = "Simulated preview — " + title
    lines = ["# " + _text(title) + " — run report", "",
             "**Run:** " + _text(info.get("run_id", run_dir.name)), "",
             "**Status:** " + _text(status.upper()) + (" — results are incomplete." if status != "completed" else "."), "",
             f"**Progress:** {_count(info.get('question_count', len(rows)))} scheduled; {len(responses)} responses saved; {len(scores)} score records saved; {_count(overall.get('ungraded_question_count'))} ungraded.", "",
             "## Whole-run statistics", "", *_overview(overall),
             "### Question-wise results", "", *_question_results(rows)]
    if info.get("error_type"):
        lines += ["**Run failure:** " + _text(info["error_type"]) + ". Earlier records remain available.", ""]
    for row in rows:
        lines += _question_detail(row)
    files = [name for name in ("run.json", "summary.json", "responses.jsonl", "scores.jsonl", "ingestion.json", "preparation.json", "model_settings.json") if (run_dir / name).exists()]
    lines += ["## Saved records", "", " · ".join(f"[{name}]({name})" for name in files), ""]
    path = run_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path

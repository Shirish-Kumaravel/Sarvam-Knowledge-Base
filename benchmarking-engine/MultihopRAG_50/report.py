"""Render saved benchmark measurements as a readable, offline Markdown report.

The summary and score logs own every reported measurement. This module never
scores answers, checks evidence again, imports the agent, or calls a judge.
"""

import html
import json
import math
from pathlib import Path
import re
from urllib.parse import quote, urlsplit


def _mapping(value) -> dict:
    """Treat absent or partial optional records as unavailable information."""
    return value if isinstance(value, dict) else {}


def _read(path: Path, *, lines: bool = False):
    """Read available records, tolerating a missing file or an unfinished log tail."""
    if not path.exists():
        return [] if lines else {}
    content = path.read_text(encoding="utf-8")
    if not lines:
        try:
            return _mapping(json.loads(content))
        except ValueError:
            return {}
    records = []
    for line in content.splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            records.append(value)
    return records


def _text(value) -> str:
    """Display untrusted text literally, including answer-local citation markers."""
    text = html.escape(str(value), quote=False)
    return re.sub(r"([\\`*_[\]#|])", r"\\\1", text)


def _cell(value) -> str:
    """Prevent source text and line breaks from creating Markdown table cells."""
    return _text(value).replace("\\|", "&#124;").replace("\r", "").replace("\n", "<br>")


def _table(headers: tuple, rows: list) -> list[str]:
    """Build a small table with every externally supplied value escaped."""
    return ["| " + " | ".join(_cell(value) for value in headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *["| " + " | ".join(_cell(value) for value in row) + " |" for row in rows], ""]


def _number(value) -> bool:
    """Accept finite saved numbers without interpreting booleans as measurements."""
    return type(value) in (int, float) and math.isfinite(value)


def _count(value) -> str:
    """Keep unavailable counts distinct from a measured zero."""
    return str(value) if type(value) is int and value >= 0 else "N/A"


def _percent(value) -> str:
    """Format saved fractional rates as human-readable percentages."""
    return f"{value * 100:.1f}%" if _number(value) else "N/A"


def _milliseconds(value) -> str:
    """Convert only the saved retrieval duration to milliseconds."""
    return f"{value * 1000:,.1f} ms" if _number(value) else "N/A"


def _decision(value, yes: str = "Yes", no: str = "No") -> str:
    """Show unknown decisions explicitly rather than treating them as false."""
    return yes if value is True else no if value is False else "N/A"


def _ratio(record: dict, numerator: str, denominator: str) -> str:
    """Show the saved numerator and denominator even when their rate is undefined."""
    return f"{_count(record.get(numerator))} / {_count(record.get(denominator))}"


def _block(value, language: str = "") -> list[str]:
    """Keep complete text or arbitrary JSON literal inside an injection-safe fence."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    longest = max((len(match.group()) for match in re.finditer(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return [fence + language, text, fence, ""]


def _reference(references: list[dict], query, index, position: int, total: int) -> dict:
    """Prefer the exact query; use position/index only for questions with no saved query."""
    if isinstance(query, str) and query:
        return next((item for item in references if item.get("query") == query), {})
    if len(references) == total and position < len(references):
        return references[position]
    if type(index) is int and 1 <= index <= len(references):
        return references[index - 1]
    return {}


def _record(records: list[dict], index, query=None) -> dict:
    """Join by an available query and never attach a conflicting question's record."""
    if query:
        match = next((item for item in records if item.get("question") == query), None)
        if match is not None:
            return match
    return next((item for item in records if item.get("question_index") == index
                 and (not query or not item.get("question"))), {})


def _questions(info: dict, references: list[dict], responses: list[dict], scores: list[dict]) -> list[dict]:
    """Preserve run order and safely pair saved questions with their original references."""
    indices = info.get("question_indices")
    if not isinstance(indices, list):
        indices = list(dict.fromkeys(item["question_index"] for item in [*responses, *scores]
                                    if "question_index" in item))
        count = info.get("question_count")
        if not indices and type(count) is int:
            indices = list(range(1, count + 1))
    rows = []
    for position, index in enumerate(indices):
        response = _record(responses, index)
        score = _record(scores, index)
        query = response.get("question") or score.get("question")
        reference = _reference(references, query, index, position, len(indices))
        query = query or reference.get("query")
        response = _record(responses, index, query)
        score = _record(scores, index, query)
        rows.append({"index": index, "query": query, "reference": reference,
                     "response": _mapping(response.get("response")), "score": score})
    return rows


def _status(row: dict, info: dict) -> str:
    """Describe pending and failed questions without inventing scoring decisions."""
    if row["score"].get("status"):
        return str(row["score"]["status"]).replace("_", " ")
    response_status = row["response"].get("status")
    if response_status and response_status != "completed":
        return str(response_status).replace("_", " ")
    if row["response"]:
        return "Not scored"
    if info.get("failed_question_index") == row["index"]:
        return "Failed before answer"
    return "Not answered"


def _overview(overall: dict, simulated_time: bool) -> list[str]:
    """Explain whole-run metrics using the summary's existing rates and denominators."""
    retrieval = _mapping(overall.get("retrieval"))
    citations = _mapping(overall.get("citations"))
    count, ungraded, correct = (overall.get(key) for key in
                               ("question_count", "ungraded_question_count", "correct_answer_count"))
    incorrect = count - ungraded - correct if all(type(item) is int for item in
                                                 (count, ungraded, correct)) else None
    evidence_count = _count(retrieval.get("evidence_question_count"))
    support_count = _count(citations.get("support_question_count"))
    return _table(("Metric", "Result", "Definition / denominator"), [
        ("Answer accuracy", _percent(overall.get("answer_accuracy")),
         f"Correct / all {_count(count)} scheduled questions; N/A until all are graded."),
        ("Answer counts", f"{_count(correct)} correct; {_count(incorrect)} incorrect; {_count(ungraded)} ungraded",
         "Ungraded includes pending questions and judge errors."),
        ("Valid response format", _percent(overall.get("response_format_valid_rate")),
         "Valid JSON responses / all scheduled questions."),
        ("Correct abstentions", _percent(overall.get("correct_abstention_rate")),
         _ratio(overall, "correct_abstention_count", "null_question_count") + " null questions."),
        ("Unnecessary abstentions", _percent(overall.get("unnecessary_abstention_rate")),
         _ratio(overall, "unnecessary_abstention_count", "answerable_question_count") + " answerable questions."),
        ("Source coverage", _percent(retrieval.get("source_coverage")),
         f"Mean labelled source URLs found / expected, per question ({evidence_count} evidence questions)."),
        ("Fact coverage", _percent(retrieval.get("evidence_text_coverage")),
         f"Mean exact labelled source/fact pairs found / expected, per question ({evidence_count} evidence questions)."),
        ("Complete evidence rate", _percent(retrieval.get("complete_evidence_rate")),
         f"Questions with every labelled fact retrieved / {evidence_count} evidence questions."),
        ("Citation metadata integrity", _percent(citations.get("integrity_valid_rate")),
         f"Valid marker/metadata checks / {_count(citations.get('integrity_question_count'))} checked questions."),
        ("Citation support", _percent(citations.get("support_rate")),
         f"Mean supported citation–claim pairs / checked pairs, per question ({support_count} available questions)."),
        ("Supported claim coverage", _percent(citations.get("supported_claim_coverage")),
         f"Mean claims supported by their citations / all claims, per question ({support_count} available questions)."),
        ("Mean retrieval time" + (" (simulated)" if simulated_time else ""),
         _milliseconds(retrieval.get("mean_retrieval_elapsed_seconds")),
         f"Mean of {_count(retrieval.get('timed_question_count'))} saved retrieval durations."),
        ("Invalid responses / judge errors",
         f"{_count(overall.get('invalid_response_count'))} / {_count(overall.get('judge_error_count'))}",
         "Invalid output is a failure; a judge error leaves correctness/support unknown."),
    ])


def _facts(reference: dict, retrieval: dict) -> list[str]:
    """Show original labelled facts with their saved found/missing decisions."""
    checks = retrieval.get("facts") or []
    evidence = reference.get("evidence_list")
    if not isinstance(evidence, list):
        if not checks:
            return ["N/A — no matching reference evidence or saved fact checks.", ""]
        evidence = [{"url": item.get("source_url"), "fact": item.get("fact")} for item in checks]
    if not evidence:
        return ["No labelled reference facts (retrieval coverage is N/A).", ""]
    lines = []
    for number, item in enumerate(evidence, 1):
        check = next((check for check in checks
                      if check.get("source_url") == item.get("url")
                      and " ".join(str(check.get("fact", "")).split()) ==
                      " ".join(str(item.get("fact", "")).split())), {})
        url = str(item.get("url", ""))
        parts = urlsplit(url)
        source = (f"[{_text(parts.hostname or 'Source')}](<{quote(url, safe=':/?&=#%')}>)"
                  if parts.scheme in ("http", "https") else _text(url or "N/A"))
        lines += [f"**Fact {number} — {_decision(check.get('retrieved'), 'Found', 'Missing')}.** {source}", "",
                  *["> " + _text(line) for line in str(item.get("fact", "N/A")).splitlines()], ""]
    return lines


def _sources(response: dict, parsed: dict) -> list[str]:
    """Keep complete citation metadata and actual retrieved context available but collapsed."""
    lines = []
    citations = parsed.get("citations")
    if isinstance(citations, dict):
        lines += ["<details>", "<summary>Complete cited source metadata</summary>", ""]
        if not citations:
            lines += ["No cited sources.", ""]
        for marker, metadata in citations.items():
            lines += [f"**{_text(marker)}**", "", *_block(metadata, "json")]
        lines += ["</details>", ""]
    context = response.get("context")
    passages = [passage for entry in context if isinstance(entry, dict) and entry.get("role") == "search"
                and isinstance(entry.get("results"), list)
                for passage in entry["results"] if isinstance(passage, dict)] if isinstance(context, list) else []
    if not passages:
        lines += ["Retrieved passages: none saved." if isinstance(context, list)
                  else "Retrieved passages: N/A — no saved context.", ""]
        return lines
    lines += ["<details>", f"<summary>Full retrieved passages and source metadata ({len(passages)})</summary>", ""]
    for number, passage in enumerate(passages, 1):
        lines += [f"**Passage {number}**", "", *_block(passage.get("text", ""), "text"),
                  *_block(passage.get("metadata"), "json")]
    return [*lines, "</details>", ""]


def _question_detail(row: dict, position: int, info: dict, simulated_time: bool) -> list[str]:
    """Explain one saved answer, evidence checks, and judge claim decisions."""
    reference, response, score = row["reference"], row["response"], row["score"]
    retrieval, citations = _mapping(score.get("retrieval")), _mapping(score.get("citations"))
    judge = _mapping(score.get("judge"))
    result = _mapping(judge.get("result"))
    parsed = {}
    try:
        parsed = _mapping(json.loads(response.get("answer", "")))
    except (TypeError, ValueError):
        pass
    answer = ("Abstained (answer: null)." if parsed.get("answer") is None else str(parsed["answer"])) if "answer" in parsed else "N/A — no parseable saved answer."
    lines = [f'<a id="question-{position}"></a>', "", f"### Question {_text(row['index'])}", "",
             f"**Status:** {_text(_status(row, info))}. **Type:** {_text(score.get('question_type') or reference.get('question_type', 'N/A'))}", "",
             "**Question:** " + _text(row["query"] or "N/A — no saved question."), "",
             "**Reference answer:** " + _text(reference.get("answer", "N/A — no matching reference.")), "",
             "**Agent answer:** " + _text(answer), ""]
    lines += _table(("Metric", "Result"), [
        ("Answer correct", _decision(score.get("answer_correct"), "Correct", "Incorrect")),
        ("Source coverage", _percent(retrieval.get("source_coverage")) + " (" + _ratio(retrieval, "retrieved_expected_source_count", "expected_source_count") + " labelled sources)"),
        ("Fact coverage", _percent(retrieval.get("evidence_text_coverage")) + " (" + _ratio(retrieval, "retrieved_expected_fact_count", "expected_fact_count") + " labelled facts)"),
        ("All labelled facts retrieved", _decision(retrieval.get("all_labelled_facts_retrieved"))),
        ("Citation metadata integrity", _decision(citations.get("integrity_valid"), "Valid", "Invalid")),
        ("Citation support", _percent(citations.get("support_rate")) + " (" + _ratio(citations, "supported_citation_claim_pair_count", "citation_claim_pair_count") + " citation–claim pairs)"),
        ("Supported claim coverage", _percent(citations.get("supported_claim_coverage")) + " (" + _ratio(citations, "supported_claim_count", "claim_count") + " claims)"),
        ("Retrieval time" + (" (simulated)" if simulated_time else ""), _milliseconds(retrieval.get("retrieval_elapsed_seconds"))),
    ])
    lines += ["**Answer judgement:** " + _text(score.get("answer_reason") or "N/A — no completed answer judgement."), "",
              "**Citation integrity judgement:** " + _text(citations.get("integrity_reason") or "N/A — no completed citation integrity judgement."), "",
              "**Reference evidence**", "", *_facts(reference, retrieval), "**Citation support decisions**", ""]
    claims = result.get("claims")
    if not isinstance(claims, list):
        lines += ["N/A — judge error; correctness and support remain unknown." if score.get("status") == "judge_error"
                  else "N/A — no saved claim decisions.", ""]
    elif not claims:
        lines += ["No factual claims were identified by the judge.", ""]
    else:
        for number, claim in enumerate(claims, 1):
            lines += [f"**Claim {number}:** " + _text(claim.get("claim", "N/A")), ""]
            pairs = claim.get("citations") or []
            lines += _table(("Citation marker", "Supports this claim"),
                            [(pair.get("marker", "N/A"), _decision(pair.get("supports_claim"))) for pair in pairs]) if pairs else ["No citations attached to this claim.", ""]
            lines += ["**Claim supported by its citations:** " + _decision(claim.get("supported_by_citations"))
                      + ". " + _text(claim.get("reason", "")), ""]
    lines += _sources(response, parsed)
    if response.get("answer") and not parsed:
        lines += ["<details>", "<summary>Unparsed saved agent reply</summary>", "",
                  *_block(response["answer"], "text"), "</details>", ""]
    return lines


def write_report(run_dir: Path, references: list[dict]) -> Path:
    """Write only report.md using the run's saved records and matching local references."""
    run_dir = Path(run_dir)
    info, summary = (_read(run_dir / name) for name in ("run.json", "summary.json"))
    responses, scores = (_read(run_dir / name, lines=True) for name in ("responses.jsonl", "scores.jsonl"))
    overall = _mapping(summary.get("overall", summary))
    rows = _questions(info, references, responses, scores)
    simulation = _mapping(info.get("simulation"))
    simulated_time = simulation.get("retrieval_times") is True
    simulated = info.get("measurement") == "scorer_simulation" or any(value is True for value in simulation.values())
    count = info.get("question_count", len(rows))
    files = _mapping(_mapping(info.get("dataset")).get("files"))
    benchmark_count = _mapping(files.get("MultiHopRAG.json")).get("records")
    status = str(info.get("status", "unknown"))
    lines = [f"# {_text(info.get('benchmark', 'Benchmark'))} — run report", "",
             "**Run:** " + _text(info.get("run_id", run_dir.name)), "",
             "**Status: " + _text(status.upper()) + "**" + (" — results are incomplete." if status != "completed" else "."), "",
             f"**Progress:** {_count(count)} scheduled questions; {len(responses)} responses saved; {len(scores)} score records saved; {_count(overall.get('ungraded_question_count'))} ungraded.", ""]
    if benchmark_count is not None:
        lines += [f"**Scope:** {_count(count)} questions in this run, from the {_count(benchmark_count)}-question benchmark snapshot.", ""]
    if info.get("error_type"):
        lines += ["**Run failure:** " + _text(info["error_type"]) + (" at question " + _text(info["failed_question_index"]) if "failed_question_index" in info else "") + ".", ""]
    if simulated:
        labels = []
        for key, label in (("agent_responses", "agent responses"), ("retrieval_results", "retrieval results"),
                           ("retrieval_times", "retrieval times"), ("judge_responses", "judge responses")):
            value = simulation.get(key)
            labels.append(label + ": " + ("simulated" if value is True else "real (not simulated)" if value is False else "unspecified"))
        lines += ["**SCORER SIMULATION / DEMO:** " + "; ".join(labels) + ".", "",
                  "This demo checks scorer behavior; its answer and retrieval results do not measure agent performance."
                  + (f" It is not a full {_count(benchmark_count)}-question benchmark result." if benchmark_count != count and benchmark_count is not None else ""), ""]
    lines += ["## Whole-run statistics", "", *_overview(overall, simulated_time),
              "Rates above use saved summary values. Retrieval and citation rates average per-question rates, rather than pooling facts or claims. "
              "N/A means undefined or unavailable: null questions have no labelled evidence; abstentions have no citation-support rate; pending questions and judge errors have no answer/support judgement. "
              "Undefined rates are excluded from the corresponding averages.", "", "### Question-type breakdown", ""]
    groups = _mapping(summary.get("by_question_type"))
    lines += _table(("Question type", "Scored / scheduled", "Answer accuracy", "Source coverage", "Fact coverage", "Citation support"), [
        (kind, _ratio(group, "questions_scored", "question_count"), _percent(group.get("answer_accuracy")),
         _percent(_mapping(group.get("retrieval")).get("source_coverage")),
         _percent(_mapping(group.get("retrieval")).get("evidence_text_coverage")),
         _percent(_mapping(group.get("citations")).get("support_rate"))) for kind, group in groups.items()
        if isinstance(group, dict)]) if groups else ["N/A — no saved question-type summary.", ""]
    lines += ["## Question overview", "", "| Question | Answer | Source coverage | Fact coverage | Citation support | Retrieval time" + (" (simulated)" if simulated_time else "") + " | Status |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for position, row in enumerate(rows, 1):
        score = row["score"]
        retrieval, citations = _mapping(score.get("retrieval")), _mapping(score.get("citations"))
        values = [_decision(score.get("answer_correct"), "Correct", "Incorrect"), _percent(retrieval.get("source_coverage")),
                  _percent(retrieval.get("evidence_text_coverage")), _percent(citations.get("support_rate")),
                  _milliseconds(retrieval.get("retrieval_elapsed_seconds")), _status(row, info)]
        lines.append(f"| [Question {_cell(row['index'])}](#question-{position}) | " + " | ".join(_cell(value) for value in values) + " |")
    lines += ["", "## Question details", ""]
    for position, row in enumerate(rows, 1):
        lines += _question_detail(row, position, info, simulated_time)
    raw_files = [name for name in ("run.json", "summary.json", "responses.jsonl", "scores.jsonl", "ingestion.json") if (run_dir / name).exists()]
    lines += ["## Saved records", "", " · ".join(f"[{name}]({name})" for name in raw_files), "",
              "Generated from saved records only; no agent or judge requests were made.", ""]
    path = run_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path

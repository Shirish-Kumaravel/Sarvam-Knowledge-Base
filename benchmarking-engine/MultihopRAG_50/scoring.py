"""Score saved retrieval first, then judge only answer correctness.

Retrieval metrics compare the actual model-visible passages with the benchmark
labels. Reference documents are used only to verify passage adjacency when a
labelled fact crosses a passage boundary. No agent, source database, or model
configuration is changed here. Judge requests remain in benchmark records.
"""

from collections import Counter, defaultdict
from copy import deepcopy
import json
import math
import re

if __package__:
    from .judge import JudgeError, judge_response
    from .provenance import check_locations, document_fingerprint
else:
    from judge import JudgeError, judge_response
    from provenance import check_locations, document_fingerprint


def _normalize(text: str) -> str:
    """Ignore whitespace differences while retaining wording, case, and punctuation."""
    return " ".join(text.split())


def _passages(response: dict) -> list[dict]:
    """Read the exact supplied search context; missing traces are measurement errors."""
    context = response.get("context")
    if not isinstance(context, list):
        raise ValueError("The agent response must contain its saved context")
    search = [entry for entry in context if isinstance(entry, dict) and entry.get("role") == "search"]
    if len(search) != 1 or not isinstance(search[0].get("results"), list):
        raise ValueError("The saved context must contain one search-results list")
    passages = search[0]["results"]
    if any(not isinstance(item, dict) or not isinstance(item.get("text"), str)
           or not isinstance(item.get("metadata"), dict) for item in passages):
        raise ValueError("Each retrieved passage must contain text and metadata")
    return passages


def _covered_windows(body: str, intervals: list[tuple[int, int]]) -> list[str]:
    """Join verified original-body spans only when they overlap or touch."""
    merged = []
    for start, end in sorted(intervals):
        if merged and (start <= merged[-1][1] or not body[merged[-1][1]:start].strip()):
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [_normalize(body[start:end]) for start, end in merged]


def _retrieval_metrics(response: dict, reference: dict, documents: list[dict]) -> dict:
    """Calculate coverage using only exact, versioned source spans verified in the corpus."""
    passages = _passages(response)
    locations = check_locations(passages, {}, documents)
    evidence = reference.get("evidence_list")
    if not isinstance(evidence, list) or any(
            not isinstance(item, dict) or not isinstance(item.get("url"), str) or not item["url"]
            or not isinstance(item.get("fact"), str) or not item["fact"].strip() for item in evidence):
        raise ValueError("Reference evidence needs a source URL and nonempty fact text")
    facts = list(dict.fromkeys((item["url"], _normalize(item["fact"])) for item in evidence))
    expected_sources = list(dict.fromkeys(url for url, _ in facts))
    by_source, intervals = defaultdict(list), defaultdict(list)
    for passage, check in zip(passages, locations["passages"]):
        if not check["valid"]:
            continue
        url = check["source_url"]
        by_source[url].append(_normalize(passage["text"]))
        location = check["location"]
        intervals[location["document_sha256"]].append((location["start_char"], location["end_char"]))

    # Version fingerprints keep spans from revised bodies separate. Article
    # URLs still determine the number of original documents, not passage IDs.
    windows = defaultdict(list)
    for document in documents:
        digest = document_fingerprint(document)
        if digest in intervals:
            windows[document["metadata"].get("url")].extend(_covered_windows(document["body"], intervals[digest]))
    fact_checks = [{"source_url": url, "fact": fact,
                    "retrieved": any(fact in text for text in by_source.get(url, []))
                                 or any(fact in text for text in windows.get(url, []))}
                   for url, fact in facts]
    source_checks = [{"source_url": url, "retrieved": url in by_source} for url in expected_sources]
    found_sources = sum(item["retrieved"] for item in source_checks)
    found_facts = sum(item["retrieved"] for item in fact_checks)
    elapsed = response.get("stats", {}).get("retrieval_elapsed_seconds")
    if elapsed is not None and (type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0):
        raise ValueError("Retrieval time must be a finite nonnegative number or absent")
    return {
        "expected_source_count": len(expected_sources),
        "retrieved_expected_source_count": found_sources,
        "source_coverage": found_sources / len(expected_sources) if expected_sources else None,
        "expected_fact_count": len(facts),
        "retrieved_expected_fact_count": found_facts,
        "fact_coverage": found_facts / len(facts) if facts else None,
        "retrieval_elapsed_seconds": elapsed, "sources": source_checks, "facts": fact_checks,
        "passage_checks": locations["passages"],
    }


def _reject_constant(value: str) -> None:
    """Reject non-JSON numbers instead of interpreting them as valid output."""
    raise ValueError("Non-finite values are not valid JSON")


def _parse_response(response: dict) -> dict:
    """Read the two-key output contract without repairing model text.

    Individual citation values are assessed by citation integrity. A malformed
    citation value must not turn an otherwise readable answer into a parsing error.
    """
    if response.get("status") != "completed" or not isinstance(response.get("answer"), str):
        raise ValueError("The agent did not return a completed text response")
    parsed = json.loads(response["answer"], parse_constant=_reject_constant)
    # Also reject overflowed JSON floats, such as 1e999, in nested metadata.
    json.dumps(parsed, allow_nan=False)
    if (not isinstance(parsed, dict) or set(parsed) != {"answer", "citations"}
            or (parsed["answer"] is not None and
                (not isinstance(parsed["answer"], str) or not parsed["answer"].strip()))
            or not isinstance(parsed["citations"], dict)):
        raise ValueError("Agent output must contain answer and citations")
    return parsed


def _citation_integrity(parsed: dict, passages: list[dict], documents: list[dict]) -> dict:
    """Score unique citation markers by usage and exact retrieved-source mapping.

    This is a pointer check, not a claim-support judgement. Include dangling
    markers and unused entries in the denominator; repeated use counts once.
    """
    used = set(re.findall(r"\[[^\[\]\r\n]*\]", parsed["answer"] or ""))
    mappings = dict(parsed["citations"])
    for marker in sorted(used):
        mappings.setdefault(marker, None)
    checks = check_locations(passages, mappings, documents)["citations"]
    for check in checks:
        marker = check["marker"]
        check["used"] = marker in used
        if not check["used"]:
            check.update(valid=False, reason="Citation entry is not used in the answer.")
        elif marker not in parsed["citations"]:
            check.update(valid=False, reason="Inline marker has no citation entry.")
    valid = sum(check["valid"] for check in checks)
    # Count articles, not markers, passages, publishers or source versions.
    # A URL contributes only through a citation that is both used and verified.
    cited_documents = {check["source_url"] for check in checks
                       if check["valid"] and check["used"] and check.get("source_url")}
    total = len(checks)
    if total:
        rate = valid / total
        reason = f"{valid} of {total} unique citation markers have valid, used passage mappings."
    elif parsed["answer"] is None:
        rate = None
        reason = "Not applicable: an abstention has no citations."
    else:
        # A substantive answer without citations fails; it does not get a free N/A.
        rate = 0.0
        reason = "The answer contains no citation markers or entries."
    return {"valid_citation_count": valid, "citation_count": total,
            "distinct_cited_document_count": len(cited_documents),
            "rate": rate, "checks": checks, "reason": reason}


def score_response(query: str, agent_response: dict, reference: dict, documents: list[dict]) -> dict:
    """Measure retrieval and citations in code, then assess answer meaning if needed."""
    if query != reference.get("query"):
        raise ValueError("The question does not match its reference record")
    # Provider usage describes the entire answering request, not just passage
    # text. Keep unknown usage as None and never add the judge's token usage.
    stats = agent_response.get("stats", {})
    if not isinstance(stats, dict):
        raise ValueError("Agent response stats must be an object")
    input_tokens = stats.get("input_tokens")
    if input_tokens is not None and (type(input_tokens) is not int or input_tokens < 0):
        raise ValueError("Answering input tokens must be a nonnegative integer or absent")
    retrieval = _retrieval_metrics(agent_response, reference, documents)
    passages = _passages(agent_response)
    # Keep the exact inputs consumed by scoring with every question. The full
    # corpus is shared and pinned in run.json, rather than repeated 50 times.
    score = {
        "question_type": reference["question_type"],
        "status": "completed", "response_format_valid": False, "abstained": None,
        "input_tokens": input_tokens,
        "inputs": {"question": query,
                   "agent_response": {"status": agent_response.get("status"),
                                      "answer": agent_response.get("answer")},
                   "reference": deepcopy(reference),
                   "retrieval": {"passages": deepcopy(passages),
                                 "elapsed_seconds": retrieval["retrieval_elapsed_seconds"]}},
        "retrieval": retrieval,
        "citation_integrity": {"valid_citation_count": None, "citation_count": None,
                               "distinct_cited_document_count": None,
                               "rate": None, "checks": [],
                               "reason": "Not assessable: the structured response is invalid."},
        "answer_correct": None, "answer_reason": None, "judge": None,
    }
    try:
        parsed = _parse_response(agent_response)
    except (TypeError, ValueError, RecursionError):
        score.update(status="invalid_response", answer_correct=False,
                     answer_reason="The response is truncated or does not match the required JSON format.",
                     judge={"status": "not_run", "reason": "invalid_agent_response"})
        return score
    score.update(response_format_valid=True, abstained=parsed["answer"] is None,
                 citation_integrity=_citation_integrity(parsed, passages, documents))
    if reference["question_type"] == "null_query":
        correct = parsed["answer"] is None
        score.update(answer_correct=correct,
                     answer_reason=("Correctly returned null for a question labelled unanswerable."
                                    if correct else "The question is labelled unanswerable; expected answer: null."),
                     judge={"status": "not_run", "reason": "null_reference"})
        return score
    if parsed["answer"] is None:
        score.update(answer_correct=False,
                     answer_reason="The agent abstained, but the benchmark has an answer.",
                     judge={"status": "not_run", "reason": "agent_abstention"})
        return score
    try:
        judgement = judge_response(query, parsed["answer"], reference["answer"])
    except JudgeError as error:
        score.update(status="judge_error", answer_reason="Answer judgement is unavailable.",
                     judge={"status": "error", **error.record})
        return score
    except Exception as error:
        # Never copy raw provider exception text into the benchmark records.
        score.update(status="judge_error", answer_reason="Answer judgement is unavailable.",
                     judge={"status": "error", "error": {"type": type(error).__name__}})
        return score
    result = judgement["result"]
    score.update(answer_correct=result["answer_correct"], answer_reason=result["answer_reason"],
                 judge={"status": "completed", **judgement})
    return score


def _mean(values) -> float | None:
    """Average measured values, excluding inapplicable or unavailable entries."""
    available = [value for value in values if value is not None]
    return sum(available) / len(available) if available else None


def _summarize_group(scores: list[dict], references: list[dict]) -> dict:
    """Summarize quality, retrieval time and answering usage with explicit denominators."""
    count = len(references)
    graded = sum(type(score["answer_correct"]) is bool for score in scores)
    correct = sum(score["answer_correct"] is True for score in scores)
    null_count = sum(reference["question_type"] == "null_query" for reference in references)
    retrieval = [score["retrieval"] for score in scores]
    citations = [score["citation_integrity"]["rate"] for score in scores]
    # Old scores have no document count. Leave those measurements unknown;
    # abstentions are recorded as zero per question but excluded from this mean.
    cited_counts = [score["citation_integrity"].get("distinct_cited_document_count")
                    for score in scores if score.get("abstained") is False]
    measured_counts = [value for value in cited_counts if value is not None]
    # Older score records have no usage field. Exclude them from the measured
    # denominator instead of treating their unknown consumption as zero.
    input_tokens = [score.get("input_tokens") for score in scores]
    return {
        "question_count": count, "questions_scored": len(scores),
        "ungraded_question_count": count - graded, "correct_answer_count": correct,
        "answer_accuracy": correct / count if count and graded == count else None,
        "invalid_response_count": sum(score["status"] == "invalid_response" for score in scores),
        "judge_error_count": sum(score["status"] == "judge_error" for score in scores),
        "null_question_count": null_count, "answerable_question_count": count - null_count,
        "input_tokens": {"measured_question_count": sum(value is not None for value in input_tokens),
                         "mean": _mean(input_tokens)},
        "retrieval": {
            "evidence_question_count": sum(item["fact_coverage"] is not None for item in retrieval),
            "source_coverage": _mean(item["source_coverage"] for item in retrieval),
            "fact_coverage": _mean(item["fact_coverage"] for item in retrieval),
            "timed_question_count": sum(item["retrieval_elapsed_seconds"] is not None for item in retrieval),
            "mean_retrieval_elapsed_seconds": _mean(item["retrieval_elapsed_seconds"] for item in retrieval),
        },
        "citation_integrity": {"assessed_question_count": sum(rate is not None for rate in citations),
                               "rate": _mean(citations)},
        "cited_documents": {"assessed_answer_count": len(measured_counts),
                            "mean": _mean(measured_counts),
                            "at_least_two_count": sum(value >= 2 for value in measured_counts)},
    }


def summarize_scores(scores: list[dict], references: list[dict]) -> dict:
    """Produce overall and per-question-type results from the saved score records."""
    if len(scores) > len(references):
        raise ValueError("There are more scores than benchmark questions")
    kinds = Counter(reference["question_type"] for reference in references)
    return {
        "overall": _summarize_group(scores, references),
        "by_question_type": {
            kind: _summarize_group([score for score in scores if score["question_type"] == kind],
                                   [reference for reference in references if reference["question_type"] == kind])
            for kind in kinds
        },
    }

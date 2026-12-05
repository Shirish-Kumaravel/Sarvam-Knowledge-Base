"""Score saved retrieval first, then ask a judge about the answer and citations.

Retrieval metrics compare the actual model-visible passages with the benchmark
labels. Reference documents are used only to verify passage adjacency when a
labelled fact crosses a passage boundary. No agent, source database, or model
configuration is changed here. Judge requests remain in benchmark records.
"""

from collections import Counter, defaultdict
import json
import math

if __package__:
    from .judge import JudgeError, judge_response
else:
    from judge import JudgeError, judge_response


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


def _covered_windows(body: str, passages: list[str]) -> list[str]:
    """Join retrieved spans only where the original article proves they touch."""
    intervals = []
    for passage in passages:
        if not passage:
            continue
        position = body.find(passage)
        while position != -1:
            intervals.append((position, position + len(passage)))
            position = body.find(passage, position + 1)
    merged = []
    for start, end in sorted(intervals):
        # Normalization leaves a single space between words. A boundary space
        # does not count as missing evidence, but intervening words do.
        if merged and (start <= merged[-1][1] or not body[merged[-1][1]:start].strip()):
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [body[start:end] for start, end in merged]


def _retrieval_metrics(response: dict, reference: dict, documents: list[dict]) -> dict:
    """Calculate URL coverage and exact labelled-fact coverage without calling a model."""
    passages = _passages(response)
    evidence = reference.get("evidence_list")
    if not isinstance(evidence, list) or any(
            not isinstance(item, dict) or not isinstance(item.get("url"), str) or not item["url"]
            or not isinstance(item.get("fact"), str) or not item["fact"].strip() for item in evidence):
        raise ValueError("Reference evidence needs a source URL and nonempty fact text")
    facts = list(dict.fromkeys((item["url"], _normalize(item["fact"])) for item in evidence))
    expected_sources = list(dict.fromkeys(url for url, _ in facts))
    by_source = defaultdict(list)
    for passage in passages:
        url = passage["metadata"].get("url")
        if isinstance(url, str):
            by_source[url].append(_normalize(passage["text"]))

    # Keep windows separate across different documents, including versions that
    # share a URL. Never glue passages together merely because search ranked
    # them next to each other.
    windows = defaultdict(list)
    for document in documents:
        url = document["metadata"].get("url")
        if url in expected_sources and url in by_source:
            windows[url].extend(_covered_windows(_normalize(document["body"]), by_source[url]))
    fact_checks = []
    for url, fact in facts:
        found = any(fact in text for text in by_source.get(url, [])) or any(fact in text for text in windows.get(url, []))
        fact_checks.append({"source_url": url, "fact": fact, "retrieved": found})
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
        "evidence_text_coverage": found_facts / len(facts) if facts else None,
        "all_labelled_facts_retrieved": found_facts == len(facts) if facts else None,
        "retrieval_elapsed_seconds": elapsed,
        "sources": source_checks,
        "facts": fact_checks,
    }


def _reject_constant(value: str) -> None:
    """Reject non-JSON numbers accepted by Python's permissive default parser."""
    raise ValueError("Non-finite values are not valid JSON")


def _parse_response(response: dict) -> dict:
    """Accept the prompted JSON shape without repairing or completing model output."""
    if response.get("status") != "completed" or not isinstance(response.get("answer"), str):
        raise ValueError("The agent did not return a completed text response")
    parsed = json.loads(response["answer"], parse_constant=_reject_constant)
    if (not isinstance(parsed, dict) or set(parsed) != {"answer", "citations"}
            or (parsed["answer"] is not None and
                (not isinstance(parsed["answer"], str) or not parsed["answer"].strip()))
            or not isinstance(parsed["citations"], dict)
            or any(not isinstance(metadata, dict) for metadata in parsed["citations"].values())):
        raise ValueError("Agent output must contain answer and citation metadata objects")
    return parsed


def _citation_metrics(result: dict, abstained: bool) -> dict:
    """Derive rates from the judge's explicit claims and citation-to-claim checks."""
    claims = result["claims"]
    pairs = [citation for claim in claims for citation in claim["citations"]]
    supported_pairs = sum(citation["supports_claim"] for citation in pairs)
    supported_claims = sum(bool(claim["citations"]) and claim["supported_by_citations"] for claim in claims)
    return {
        "integrity_valid": result["citation_integrity_valid"],
        "integrity_reason": result["citation_integrity_reason"],
        "claim_count": len(claims),
        "citation_claim_pair_count": len(pairs),
        "supported_citation_claim_pair_count": supported_pairs,
        "supported_claim_count": supported_claims,
        "support_rate": None if abstained else supported_pairs / len(pairs) if pairs else 0.0,
        "supported_claim_coverage": None if abstained else supported_claims / len(claims) if claims else 0.0,
    }


def score_response(query: str, agent_response: dict, reference: dict, documents: list[dict]) -> dict:
    """Compute deterministic retrieval statistics, then perform one independent judgement."""
    if query != reference.get("query"):
        raise ValueError("The question does not match its reference record")
    score = {
        "question_type": reference["question_type"],
        "status": "completed",
        "response_format_valid": False,
        "abstained": None,
        "retrieval": _retrieval_metrics(agent_response, reference, documents),
        "answer_correct": None,
        "answer_reason": None,
        "citations": None,
        "judge": None,
    }
    try:
        parsed = _parse_response(agent_response)
    except (TypeError, ValueError, RecursionError):
        # Invalid output is an agent failure, not an ungraded semantic answer.
        # Preserve retrieval measurements and do not spend on a judge request.
        score.update(status="invalid_response", answer_correct=False,
                     answer_reason="The agent response is truncated or does not match the required JSON format.",
                     citations={"integrity_valid": False,
                                "integrity_reason": "Citation metadata could not be read from valid agent JSON.",
                                "claim_count": None, "citation_claim_pair_count": None,
                                "supported_citation_claim_pair_count": None, "supported_claim_count": None,
                                "support_rate": None, "supported_claim_coverage": None},
                     judge={"status": "not_run", "reason": "invalid_agent_response"})
        return score
    score.update(response_format_valid=True, abstained=parsed["answer"] is None)
    try:
        judgement = judge_response(agent_response, reference)
    except JudgeError as error:
        score.update(status="judge_error", judge={"status": "error", **error.record})
        return score
    except Exception as error:
        # Do not log arbitrary provider exception messages; they can contain
        # upstream response bodies. The runner stops on this explicit status.
        score.update(status="judge_error", judge={"status": "error", "error": {"type": type(error).__name__}})
        return score
    result = judgement["result"]
    score.update(answer_correct=result["answer_correct"], answer_reason=result["answer_reason"],
                 citations=_citation_metrics(result, score["abstained"]),
                 judge={"status": "completed", **judgement})
    return score


def _mean(values) -> float | None:
    """Average available measurements; undefined measurements do not become zero."""
    available = [value for value in values if value is not None]
    return sum(available) / len(available) if available else None


def _summarize_group(scores: list[dict], references: list[dict]) -> dict:
    """Summarize one known denominator, exposing incomplete grading explicitly."""
    count = len(references)
    graded = sum(type(score["answer_correct"]) is bool for score in scores)
    correct = sum(score["answer_correct"] is True for score in scores)
    null_count = sum(reference["question_type"] == "null_query" for reference in references)
    answerable_count = count - null_count
    null_scores = [score for score in scores if score["question_type"] == "null_query"]
    answerable_scores = [score for score in scores if score["question_type"] != "null_query"]
    correct_abstentions = sum(score["abstained"] is True and score["answer_correct"] is True for score in null_scores)
    unnecessary_abstentions = sum(score["abstained"] is True for score in answerable_scores)
    retrieval = [score["retrieval"] for score in scores]
    evidence_scores = [item for item in retrieval if item["evidence_text_coverage"] is not None]
    citations = [score["citations"] for score in scores if score["citations"] is not None]
    null_graded = sum(type(score["answer_correct"]) is bool for score in null_scores)
    return {
        "question_count": count,
        "questions_scored": len(scores),
        "ungraded_question_count": count - graded,
        "correct_answer_count": correct,
        "answer_accuracy": correct / count if count and graded == count else None,
        "invalid_response_count": sum(score["status"] == "invalid_response" for score in scores),
        "judge_error_count": sum(score["status"] == "judge_error" for score in scores),
        "response_format_valid_rate": sum(score["response_format_valid"] for score in scores) / count
                                      if count and len(scores) == count else None,
        "null_question_count": null_count,
        "correct_abstention_count": correct_abstentions,
        "correct_abstention_rate": correct_abstentions / null_count
                                   if null_count and null_graded == null_count else None,
        "answerable_question_count": answerable_count,
        "unnecessary_abstention_count": unnecessary_abstentions,
        "unnecessary_abstention_rate": unnecessary_abstentions / answerable_count
                                       if answerable_count and len(answerable_scores) == answerable_count else None,
        "retrieval": {
            "evidence_question_count": len(evidence_scores),
            "source_coverage": _mean(item["source_coverage"] for item in retrieval),
            "evidence_text_coverage": _mean(item["evidence_text_coverage"] for item in retrieval),
            "complete_evidence_rate": _mean(item["all_labelled_facts_retrieved"] for item in retrieval),
            "timed_question_count": sum(item["retrieval_elapsed_seconds"] is not None for item in retrieval),
            "mean_retrieval_elapsed_seconds": _mean(item["retrieval_elapsed_seconds"] for item in retrieval),
        },
        "citations": {
            "judged_question_count": sum(score["judge"] is not None and score["judge"].get("status") == "completed"
                                         for score in scores),
            "integrity_question_count": len(citations),
            "support_question_count": sum(item["support_rate"] is not None for item in citations),
            "integrity_valid_rate": _mean(item["integrity_valid"] for item in citations),
            "support_rate": _mean(item["support_rate"] for item in citations),
            "supported_claim_coverage": _mean(item["supported_claim_coverage"] for item in citations),
        },
    }


def summarize_scores(scores: list[dict], references: list[dict]) -> dict:
    """Report overall and per-kind results against all scheduled reference questions."""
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

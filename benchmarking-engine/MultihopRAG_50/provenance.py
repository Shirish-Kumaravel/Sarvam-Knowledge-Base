"""Verify that retrieved passages and citations identify exact original-source spans.

Locations refer to Unicode characters in the unchanged stored body: start is
inclusive and end is exclusive. Source fingerprints are recomputed from the
benchmark's own source records, without reading the agent's database.
"""

import hashlib
import json
import re


def _json(value) -> str:
    """Compare complete JSON values without losing distinctions such as true versus 1."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def document_fingerprint(document: dict) -> str:
    """Identify the exact original body and source metadata using the ingestion rule."""
    payload = {"body": document["body"], "metadata": document["metadata"]}
    return hashlib.sha256(_json(payload).encode("utf-8")).hexdigest()


def _check_passage(passage: dict, documents: dict[str, dict], index: int) -> dict:
    """Validate one location against its versioned original source and exact text."""
    metadata = passage.get("metadata", {})
    source = metadata.get("source") if isinstance(metadata, dict) else None
    location = metadata.get("location") if isinstance(metadata, dict) else None
    check = {"index": index, "valid": False, "reason": "Missing source metadata or passage location.",
             "source_url": source.get("url") if isinstance(source, dict) else None,
             "location": location}
    if (not isinstance(metadata, dict) or set(metadata) != {"source", "location"}
            or not isinstance(source, dict) or not isinstance(location, dict)
            or set(location) != {"document_sha256", "start_char", "end_char"}):
        return check
    digest, start, end = (location.get(key) for key in ("document_sha256", "start_char", "end_char"))
    if not isinstance(digest, str) or digest not in documents:
        return {**check, "reason": "The cited source version is absent from the benchmark corpus."}
    document = documents[digest]
    if _json(source) != _json(document["metadata"]):
        return {**check, "reason": "Source metadata does not match the identified original document."}
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(document["body"]):
        return {**check, "reason": "Character bounds are invalid for the identified source body."}
    if document["body"][start:end] != passage.get("text"):
        return {**check, "reason": "The text does not equal the exact source slice at these bounds."}
    return {**check, "valid": True, "reason": "Exact source version, metadata, and character range verified."}


def check_locations(passages: list[dict], citations: dict, documents: list[dict]) -> dict:
    """Check actual retrieved spans and complete citation mappings without a model call.

    A valid source location alone is insufficient: the citation must match a
    passage actually supplied to the answering model. Callers include dangling
    inline markers with a None value so those are recorded as failures too.
    """
    originals = {document_fingerprint(document): document for document in documents}
    checks = [_check_passage(passage, originals, index) for index, passage in enumerate(passages, 1)]
    verified = {_json(passage["metadata"]): check for passage, check in zip(passages, checks) if check["valid"]}
    citation_checks = []
    for marker, metadata in citations.items():
        source = metadata.get("source") if isinstance(metadata, dict) else None
        check = {"marker": marker, "valid": False,
                 "reason": "Citation metadata does not match a verified retrieved passage.",
                 "source_url": source.get("url") if isinstance(source, dict) else None,
                 "location": metadata.get("location") if isinstance(metadata, dict) else None}
        if not isinstance(marker, str) or not re.fullmatch(r"\[[1-9]\d*\]", marker):
            check["reason"] = "The citation marker is not a positive numbered marker."
        elif isinstance(metadata, dict):
            matched = verified.get(_json(metadata))
            if matched is not None:
                check.update(valid=True, reason=matched["reason"], source_url=matched["source_url"],
                             location=matched["location"])
        citation_checks.append(check)
    valid_citations = sum(check["valid"] for check in citation_checks)
    return {"passage_count": len(checks), "valid_passage_count": sum(check["valid"] for check in checks),
            "citation_count": len(citation_checks), "valid_citation_count": valid_citations,
            "citation_location_valid_rate": valid_citations / len(citation_checks) if citation_checks else None,
            "passages": checks, "citations": citation_checks}

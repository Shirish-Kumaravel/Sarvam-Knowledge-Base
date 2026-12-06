"""Prepare source-mapped sections with resumable, auditable Cisco model calls.

Original source storage is read-only. Python creates exact source blocks; the
shared LLM only proposes contiguous groups and short navigation descriptions.
Each attempted call is recorded in this method's preparation.sqlite3. Validated
work units can be reused after interruption, while an incomplete preparation
is never returned as a usable section collection.
"""

from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time

import llm_provider
from llm_provider.config import load_config

from ....instances.storage import source_summary
from .prompts import build_messages


SETTING_KEYS = ("max_section_words", "max_description_words", "max_label_words",
                "preparation_batch_words", "preparation_batch_blocks",
                "preparation_output_tokens")


def _checked_settings(settings: dict) -> dict:
    """Reject invalid preparation limits without coupling reuse to retrieval settings."""
    checked = {key: settings[key] for key in SETTING_KEYS}
    if any(type(value) is not int or value <= 0 for value in checked.values()):
        raise ValueError("Hierarchical preparation limits must be positive integers")
    if checked["preparation_batch_words"] < checked["max_section_words"]:
        raise ValueError("A preparation batch must allow at least one maximum-size source block")
    return checked


def _source_snapshot(instance_path: Path) -> tuple[list[dict], dict]:
    """Copy a consistent source snapshot, closing its transaction before any model call."""
    uri = (instance_path / "source.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as database:
        database.row_factory = sqlite3.Row
        database.execute("BEGIN")
        summary = source_summary(database)
        articles = [{"docid": row["docid"], "document_sha256": row["document_sha256"],
                     "body": row["body"], "metadata": json.loads(row["metadata"])}
                    for row in database.execute(
                        "SELECT docid, document_sha256, body, metadata FROM documents ORDER BY docid")]
    return articles, summary


def _paragraph_ranges(body: str) -> list[tuple[int, int]]:
    """Keep all original whitespace while locating nonempty blank-line paragraphs."""
    ranges, start = [], 0
    for separator in re.finditer(r"\n[ \t\r]*\n(?:[ \t\r]*\n)*", body):
        end = separator.end()
        if body[start:end].strip():
            ranges.append((start, end))
            start = end
    if body[start:].strip():
        ranges.append((start, len(body)))
    elif ranges:
        ranges[-1] = (ranges[-1][0], len(body))
    return ranges


def _split_range(body: str, start: int, end: int, limit: int):
    """Split an oversized paragraph at a nearby sentence end, or a word boundary."""
    words = list(re.finditer(r"\S+", body[start:end]))
    first, cursor = 0, start
    while first < len(words):
        last = min(first + limit, len(words))
        if last < len(words):
            # Prefer the last complete sentence inside the allowance. A very
            # long sentence still receives complete, non-overlapping word slices.
            for index in range(last - 1, first - 1, -1):
                if re.search(r"[.!?。！？][\"'”’)\]]*$", words[index].group()):
                    last = index + 1
                    break
        stop = end if last == len(words) else start + words[last].start()
        yield cursor, stop
        cursor, first = stop, last


def _source_blocks(body: str, limit: int) -> list[dict]:
    """Number exact source spans, ensuring every nonempty block fits a section."""
    blocks = []
    for start, end in _paragraph_ranges(body):
        for block_start, block_end in _split_range(body, start, end, limit):
            text = body[block_start:block_end]
            blocks.append({"block_id": len(blocks) + 1, "start_char": block_start,
                           "end_char": block_end, "text": text, "word_count": len(text.split())})
    return blocks


def _work_units(blocks: list[dict], settings: dict):
    """Batch consecutive blocks within both source-word and output-size allowances."""
    unit, words = [], 0
    for block in blocks:
        if unit and (words + block["word_count"] > settings["preparation_batch_words"]
                     or len(unit) >= settings["preparation_batch_blocks"]):
            yield unit
            unit, words = [], 0
        unit.append(block)
        words += block["word_count"]
    if unit:
        yield unit


def _validated_groups(text: str, blocks: list[dict], settings: dict) -> list[dict]:
    """Accept only a complete ordered partition, deriving ranges without model offsets."""
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        raise ValueError("Section preparation returned invalid JSON") from None
    if (not isinstance(payload, dict) or set(payload) != {"sections"}
            or not isinstance(payload["sections"], list) or not payload["sections"]):
        raise ValueError("Section preparation must return a nonempty sections list")
    available = {block["block_id"]: block for block in blocks}
    expected, final = blocks[0]["block_id"], blocks[-1]["block_id"]
    groups = []
    for section in payload["sections"]:
        if (not isinstance(section, dict)
                or set(section) != {"first_block", "last_block", "label", "description"}):
            raise ValueError("A prepared section has invalid fields")
        first, last = section["first_block"], section["last_block"]
        if (type(first) is not int or type(last) is not int
                or first != expected or not first <= last <= final):
            raise ValueError("Prepared sections must cover every input block once, in order")
        if sum(available[number]["word_count"] for number in range(first, last + 1)) > settings["max_section_words"]:
            raise ValueError("A prepared section exceeds the source-word limit")
        for field in ("label", "description"):
            value = section[field]
            if (not isinstance(value, str) or not value.strip()
                    or len(value.split()) > settings[f"max_{field}_words"]):
                raise ValueError("A prepared section has an empty or oversized navigation field")
        groups.append({"label": section["label"].strip(), "description": section["description"].strip(),
                       "start_char": available[first]["start_char"],
                       "end_char": available[last]["end_char"]})
        expected = last + 1
    if expected != final + 1:
        raise ValueError("Prepared sections omitted input blocks")
    return groups


def _open_work_store(path: Path) -> sqlite3.Connection:
    """Keep durable call attempts separate from both source storage and the final index."""
    path.parent.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(path)
    database.row_factory = sqlite3.Row
    with database:
        database.execute(
            "CREATE TABLE IF NOT EXISTS attempts ("
            "attempt_id INTEGER PRIMARY KEY, work_key TEXT NOT NULL, identity TEXT NOT NULL, "
            "started_at TEXT NOT NULL, finished_at TEXT, status TEXT NOT NULL, "
            "messages TEXT NOT NULL, raw_reply TEXT, usage TEXT, error TEXT)"
        )
        database.execute("CREATE INDEX IF NOT EXISTS attempts_work ON attempts(work_key, status)")
    return database


def _work_identity(article: dict, messages: list[dict], settings: dict, config) -> tuple[str, dict]:
    """Fingerprint exact prompts and safe model settings without serializing credentials."""
    encoded = json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    identity = {"format_version": 1, "document_sha256": article["document_sha256"],
                "input_sha256": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
                "provider": config.provider, "requested_model": config.model,
                "reasoning_effort": config.reasoning_effort, "settings": settings}
    encoded_identity = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded_identity.encode("utf-8")).hexdigest(), identity


def _usage_record(reply, elapsed: float) -> dict:
    """Record comparable returned usage, preserving unknown token counts as null."""
    if reply is None:
        return {"input_tokens": None, "output_tokens": None, "elapsed_seconds": elapsed}
    return {"provider": reply.provider, "requested_model": reply.requested_model,
            "model": reply.model, "status": reply.status, "finish_reason": reply.finish_reason,
            "response_id": reply.response_id, "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens, "elapsed_seconds": elapsed}


def _generate_groups(database, work_key: str, identity: dict, messages: list[dict],
                     blocks: list[dict], settings: dict, stats: dict) -> list[dict]:
    """Save each call before execution, then validate or record a safe failure and stop."""
    if identity["provider"] != "cisco":
        raise ValueError("Hierarchical section generation requires the Cisco provider")
    with database:
        cursor = database.execute(
            "INSERT INTO attempts(work_key, identity, started_at, status, messages) VALUES (?, ?, ?, ?, ?)",
            (work_key, json.dumps(identity), datetime.now(timezone.utc).isoformat(), "started",
             json.dumps(messages, ensure_ascii=False)),
        )
        attempt_id = cursor.lastrowid
    started, reply, status, error = time.perf_counter(), None, "failed", None
    stats["model_calls"] += 1
    try:
        reply = llm_provider.call_llm(messages, max_output_tokens=settings["preparation_output_tokens"])
        if (reply.provider != "cisco" or reply.requested_model != identity["requested_model"]):
            raise ValueError("The section preparation provider or requested model changed during the call")
        if reply.status != "completed":
            status = "truncated" if reply.status == "truncated" else "invalid"
            raise ValueError("Section preparation did not return a completed response")
        status = "invalid"
        groups = _validated_groups(reply.text, blocks, settings)
        status = "completed"
        stats["prepared_work_units"] += 1
        return groups
    except BaseException as failure:
        # Never persist arbitrary exception messages: upstream errors may contain
        # credentials. The raw model reply is retained separately for inspection.
        error = {"error_type": type(failure).__name__}
        if isinstance(failure, llm_provider.LLMError):
            error.update(code=failure.code, stage=failure.stage, http_status=failure.http_status)
        raise
    finally:
        usage = _usage_record(reply, time.perf_counter() - started)
        for field in ("input_tokens", "output_tokens"):
            value = usage[field]
            if value is None:
                stats[f"unknown_{field.removesuffix('_tokens')}_usage_calls"] += 1
            else:
                stats[field] += value
        with database:
            database.execute(
                "UPDATE attempts SET finished_at = ?, status = ?, raw_reply = ?, usage = ?, error = ? "
                "WHERE attempt_id = ?",
                (datetime.now(timezone.utc).isoformat(), status,
                 reply.text if reply is not None else None, json.dumps(usage),
                 json.dumps(error) if error is not None else None, attempt_id),
            )


def prepare_sections(instance_path: Path, *, settings: dict) -> dict:
    """Return complete source-mapped sections, reusing only compatible validated work."""
    started = time.perf_counter()
    instance_path, settings = Path(instance_path), _checked_settings(settings)
    articles, summary = _source_snapshot(instance_path)
    stats = {"model_calls": 0, "input_tokens": 0, "output_tokens": 0,
             "unknown_input_usage_calls": 0, "unknown_output_usage_calls": 0,
             "elapsed_seconds": 0.0, "reused_work_units": 0, "prepared_work_units": 0}
    config = None
    work_path = instance_path / "retrieval/hierarchical/preparation.sqlite3"
    with closing(_open_work_store(work_path)) as database:
        for article in articles:
            article["sections"] = []
            blocks = _source_blocks(article["body"], settings["max_section_words"])
            for unit in _work_units(blocks, settings):
                if config is None:
                    config = load_config()
                messages = build_messages(article["metadata"], unit, settings)
                work_key, identity = _work_identity(article, messages, settings, config)
                previous = database.execute(
                    "SELECT raw_reply FROM attempts WHERE work_key = ? AND status = 'completed' "
                    "ORDER BY attempt_id DESC LIMIT 1", (work_key,),
                ).fetchone()
                if previous is None:
                    groups = _generate_groups(database, work_key, identity, messages, unit, settings, stats)
                else:
                    groups = _validated_groups(previous["raw_reply"], unit, settings)
                    stats["reused_work_units"] += 1
                for group in groups:
                    number = len(article["sections"]) + 1
                    article["sections"].append({"section_id": f"{article['docid']}/section-{number:06d}", **group})
    # A source ingestion may have happened while preparation called the model.
    # Its valid work remains cached, but mixed snapshots cannot become an index.
    _, current = _source_snapshot(instance_path)
    if current["corpus_fingerprint"] != summary["corpus_fingerprint"]:
        raise ValueError("Source content changed during hierarchical preparation")
    stats["elapsed_seconds"] = time.perf_counter() - started
    return {"articles": articles, **summary, "preparation": stats}

"""Gather source-linked clues with cheap searches, then balance their passages.

The existing whole-question hybrid remains a fallback queue. Conservative text
rules add publisher-scoped BM25 queues; round-robin allocation replaces the
expensive reranker. Only original source text/metadata/locations leave retrieval.
"""

from collections import Counter
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import time

from .. import hybrid_rrf_weighted_k10 as hybrid
from ..bm25 import _query_expression, _read_database
from ..passages import make_passage
from . import catalogue
from .question import plan_question


SETTINGS = {**deepcopy(hybrid.SETTINGS),
            "planner": "publisher_reporting_clauses_v1",
            "block_search": "publisher_filtered_body_bm25",
            "candidate_pool_per_block": 100,
            "selection": "round_robin_blocks_then_whole_question",
            "publication_date_filter": "explicit_published_on_original_calendar_day",
            "question_analysis_llm_calls": 0,
            "reranker": None}


def prepare(instance_path: Path) -> dict:
    """Reuse both passage indexes and prepare only a small metadata projection."""
    started = time.perf_counter()
    instance_path = Path(instance_path)
    prepared = deepcopy(hybrid.prepare(instance_path))
    metadata = catalogue.prepare_catalogue(instance_path, prepared["corpus_fingerprint"])
    prepared["method"] = "metadata_aware"
    prepared["settings"] = deepcopy(SETTINGS)
    prepared["catalogue"] = metadata
    prepared["reused"] = bool(prepared["reused"] and metadata["reused"])
    prepared["preparation_elapsed_seconds"] = time.perf_counter() - started
    return prepared


def _rank_block(block: dict, instance_path: Path) -> list[tuple[str, int, int]]:
    """Apply source/date restrictions before choosing the top body-text matches.

    Attaching the catalogue read-only lets SQLite join publisher membership with
    all indexed passages. Filtering the global top 100 afterward would lose
    candidates which are weak globally but strong within the requested source.
    """
    expression = _query_expression(block["text"])
    if not expression or not block.get("publisher_key"):
        return []
    components = hybrid.weighted.equal_weight
    word_path, _ = components._index_paths(Path(instance_path))
    with closing(_read_database(word_path)) as database:
        metadata_uri = catalogue.catalogue_path(instance_path).resolve().as_uri() + "?mode=ro"
        database.execute("ATTACH DATABASE ? AS metadata_catalogue", (metadata_uri,))
        date_clause = " AND a.publication_day = ?" if block.get("publication_date") else ""
        parameters = [expression, block["publisher_key"]]
        if block.get("publication_date"):
            parameters.append(block["publication_date"])
        parameters.append(SETTINGS["candidate_pool_per_block"])
        hits = database.execute(
            "SELECT passages.docid, passages.start_char, passages.end_char "
            "FROM passages JOIN metadata_catalogue.articles AS a ON a.docid = passages.docid "
            "WHERE passages MATCH ? AND a.publisher_key = ?" + date_clause +
            " ORDER BY bm25(passages), passages.rowid LIMIT ?", parameters,
        )
        return [(str(row["docid"]), int(row["start_char"]), int(row["end_char"])) for row in hits]


def _candidate_queues(question: str, instance_path: Path, plan: dict) -> list[dict]:
    """Build one queue per clear clause plus the unchanged full-question hybrid.

    Per-clause work uses BM25 only. The full original question is embedded once,
    exactly as in the accepted hybrid. Each queue has a 100-candidate ceiling;
    their union can be larger and is never passed wholesale to the answerer.
    """
    queues = []
    for number, block in enumerate(plan["blocks"], 1):
        queues.append({"label": f"block-{number}", "block": deepcopy(block),
                       "rows": _rank_block(block, instance_path)})
    components = hybrid.weighted.equal_weight
    rows = hybrid.weighted.fuse_rankings(
        components._rank_bm25(question, instance_path),
        components._rank_dense(question, instance_path),
        top_k=SETTINGS["candidate_pool_per_method"],
        max_passages_per_article=SETTINGS["candidate_pool_per_method"],
        rrf_k=SETTINGS["rrf_k"],
    )
    queues.append({"label": "whole-question-hybrid", "rows": rows})
    return queues


def _select_rows(queues: list[dict], *, top_k: int = 16,
                 max_passages_per_article: int = 6) -> list[tuple[str, int, int]]:
    """Give each queue a turn, skipping exact duplicates and capped articles.

    An eligible hit gets an allocation slot; this is not proof that it supports
    the clause. Different articles from one publisher remain separate articles.
    With no clear blocks, selection uses only the full-question hybrid shortlist.
    """
    if (type(top_k) is not int or top_k < 1
            or type(max_passages_per_article) is not int or max_passages_per_article < 1):
        raise ValueError("Selection requires positive integer limits")
    iterators = [iter(queue["rows"]) for queue in queues]
    selected, seen, counts = [], set(), Counter()
    while len(selected) < top_k:
        progress = False
        for iterator in iterators:
            for candidate in iterator:
                row = tuple(candidate)
                if row in seen or counts[row[0]] >= max_passages_per_article:
                    continue
                selected.append(row)
                seen.add(row)
                counts[row[0]] += 1
                progress = True
                break
            if len(selected) == top_k:
                break
        if not progress:
            break
    return selected


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Plan locally, search the prepared indexes, and return exact source slices."""
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if not question.strip():
        return []
    instance_path = Path(instance_path)
    prepared = prepare(instance_path)
    if not prepared["passage_count"]:
        return []
    plan = plan_question(question, catalogue.publisher_names(instance_path))
    queues = _candidate_queues(question, instance_path, plan)
    rows = _select_rows(queues, top_k=SETTINGS["top_k"],
                        max_passages_per_article=SETTINGS["max_passages_per_article"])
    passages = []
    with closing(_read_database(instance_path / "source.sqlite3")) as sources:
        for docid, start, end in rows:
            document = sources.execute("SELECT body, metadata FROM documents WHERE docid = ?", (docid,)).fetchone()
            passages.append(make_passage(document["body"], json.loads(document["metadata"]), start, end))
    return passages

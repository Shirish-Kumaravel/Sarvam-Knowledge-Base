"""Search fixed source-linked requirements with the existing hybrid indexes.

Publisher labels come from the instance's original metadata, never a hardcoded
list or benchmark labels. Every requirement uses the same 2:1 BM25/mLateOn
fusion as the full question. Source restrictions apply before branch limits.
Selection gives each independent information need a turn under one shared
sixteen-passage allowance; it does not claim to verify factual support.
"""

from collections import Counter
from contextlib import closing
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .. import hybrid_bm25_mlateon as baseline


@lru_cache(maxsize=4)
def _load_catalogue(path: str, modified_ns: int, size: int) -> dict:
    """Cache source metadata only, without copying article bodies into planning."""
    with closing(baseline.mlate_search._read_database(Path(path))) as database:
        documents = {row["docid"]: json.loads(row["metadata"]) for row in database.execute(
            "SELECT docid,metadata FROM documents ORDER BY docid")}
    publishers = sorted({metadata["source"] for metadata in documents.values()
                         if isinstance(metadata.get("source"), str)
                         and metadata["source"].strip()})
    return {"documents": documents, "publishers": publishers}


def catalogue(instance_path: Path) -> dict:
    """Read the current instance's publisher dictionary; no derived file is written."""
    path = Path(instance_path) / "source.sqlite3"
    stat = path.stat()
    return deepcopy(_load_catalogue(str(path), stat.st_mtime_ns, stat.st_size))


def _fuse(word_rows: list[tuple], semantic_rows: list[tuple]) -> list[tuple]:
    """Keep the complete unique 2:1 / constant-ten ranking before final allocation."""
    size = len(set(word_rows) | set(semantic_rows))
    if not size:
        return []
    return baseline.fuse_rankings(word_rows, semantic_rows, top_k=size,
                                  max_passages_per_article=size, rrf_k=10)


def rank_original(question: str, instance_path: Path) -> list[tuple]:
    """Retain the unchanged original-question hybrid as the first evidence queue."""
    return _fuse(baseline._rank_bm25(question, instance_path),
                 baseline._rank_mlateon(question, instance_path))


def _rank_word(query: str, instance_path: Path, allowed: set[str] | None) -> list[tuple]:
    """Filter by the requested publisher before taking a hundred BM25 matches."""
    if allowed is None:
        return baseline._rank_bm25(query, instance_path)
    expression = baseline._query_expression(query)
    if not allowed or not expression:
        return []
    word_path, _ = baseline._index_paths(instance_path)
    identifiers = sorted(allowed)
    placeholders = ",".join("?" for _ in identifiers)
    with closing(baseline.word_search._read_database(word_path)) as database:
        hits = database.execute(
            "SELECT docid,start_char,end_char FROM passages WHERE passages MATCH ? "
            f"AND docid IN ({placeholders}) ORDER BY bm25(passages),rowid LIMIT ?",
            [expression, *identifiers, baseline.SETTINGS["candidate_pool_per_method"]])
        return [(str(row["docid"]), int(row["start_char"]), int(row["end_char"])) for row in hits]


def _rank_semantic(query: str, instance_path: Path, allowed: set[str] | None) -> list[tuple]:
    """Score original saved vectors only within the requested source membership."""
    if allowed is None:
        return baseline._rank_mlateon(query, instance_path)
    if not allowed:
        return []
    _, path = baseline._index_paths(instance_path)
    index = baseline.mlate_search._index(path)
    positions = np.flatnonzero(np.isin(index["docids"], sorted(allowed)))
    if not len(positions):
        return []
    encoder = baseline.mlate_search._get_encoder()
    vectors = baseline.mlate_search._checked_vectors(
        encoder.encode_query(query), encoder.identity["dimensions"])
    if not len(vectors):
        raise ValueError("The requirement has no semantic query vectors")
    scores = np.asarray(encoder.score(
        vectors, [index["passage_vectors"][position] for position in positions]), dtype=np.float32)
    if scores.shape != (len(positions),) or not np.isfinite(scores).all():
        raise ValueError("mLateOn returned invalid requirement-passage scores")
    ranked = positions[np.argsort(-scores, kind="stable")[:baseline.SETTINGS["candidate_pool_per_method"]]]
    return [(str(index["docids"][row]), int(index["starts"][row]), int(index["ends"][row]))
            for row in ranked]


def rank_requirement(requirement: dict, instance_path: Path, metadata: dict) -> list[tuple]:
    """Rank one complete need while preserving any explicitly assigned publisher.

    A null source remains unfiltered. The planner's canonical source value must
    come from this instance's publisher dictionary. No inferred publication
    dates, answer entities or source-specific regexes are used as filters.
    """
    source = requirement["source"]
    if source is not None and source not in metadata["publishers"]:
        raise ValueError("The planned source is absent from the instance catalogue")
    allowed = (None if source is None else
               {docid for docid, fields in metadata["documents"].items()
                if fields.get("source") == source})
    query = requirement["search_query"]
    return _fuse(_rank_word(query, instance_path, allowed),
                 _rank_semantic(query, instance_path, allowed))


def select_rows(queues: list[list[tuple]], *, top_k: int = 16,
                max_passages_per_article: int = 6) -> list[tuple]:
    """Interleave original-query and requirement evidence without losing provenance.

    Queue zero is the original hybrid. Each queue takes its best eligible new
    passage per turn. Identical source ranges are skipped, but equivalent facts
    from different requested sources remain distinct evidence. A queue's turn
    is an allocation choice, not a proof its passage establishes the requirement.
    """
    if (type(top_k) is not int or top_k < 1
            or type(max_passages_per_article) is not int or max_passages_per_article < 1):
        raise ValueError("Selection requires positive integer passage limits")
    iterators = [iter(queue) for queue in queues]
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

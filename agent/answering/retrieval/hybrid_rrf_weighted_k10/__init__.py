"""Test a smaller RRF constant while preserving the weighted 2:1 experiment.

Only the constant changes, from 60 to 10. Existing candidate searches, passage
vectors, source records, answering workflow and all earlier methods stay intact.
"""

from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import time

from .. import hybrid_rrf_weighted as weighted
from ..passages import make_passage


SETTINGS = {**deepcopy(weighted.SETTINGS), "rrf_k": 10}


def prepare(instance_path: Path) -> dict:
    """Reuse validated component indexes and record the constant-10 experiment.

    The existing preparation refuses incompatible indexes instead of rebuilding.
    Copy its result so this method never changes the original settings or identity.
    """
    started = time.perf_counter()
    prepared = deepcopy(weighted.prepare(instance_path))
    prepared["method"] = "hybrid_rrf_weighted_k10"
    prepared["settings"] = deepcopy(SETTINGS)
    prepared["preparation_elapsed_seconds"] = time.perf_counter() - started
    return prepared


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Fuse the unchanged candidate lists with weights 2:1 and constant 10."""
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if not question.strip():
        return []
    instance_path = Path(instance_path)
    prepared = prepare(instance_path)
    if not prepared["passage_count"]:
        return []

    # Reuse the same raw top-100 searches and weighted scoring implementation.
    # Passing the constant explicitly avoids changing either shared module.
    candidates = weighted.equal_weight
    rows = weighted.fuse_rankings(
        candidates._rank_bm25(question, instance_path),
        candidates._rank_dense(question, instance_path),
        top_k=SETTINGS["top_k"],
        max_passages_per_article=SETTINGS["max_passages_per_article"],
        rrf_k=SETTINGS["rrf_k"],
    )

    # Return exact source slices, with the same metadata and citation locations.
    passages = []
    with closing(candidates.dense_search._read_database(instance_path / "source.sqlite3")) as sources:
        for docid, start, end in rows:
            document = sources.execute(
                "SELECT body, metadata FROM documents WHERE docid = ?", (docid,),
            ).fetchone()
            passages.append(make_passage(document["body"], json.loads(document["metadata"]), start, end))
    return passages

"""Select up to sixteen BM25 passages, with at most six from each article.

This method shares the baseline's unchanged 256-word, 32-word-overlap index.
Only result selection differs: walk BM25 order until sixteen eligible passages
have been found or all matches are exhausted. Source IDs stay inside retrieval.
"""

from collections import Counter
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import sqlite3

# Keep query matching and representation preparation identical to the baseline.
# Neither its settings nor its saved index metadata are modified by this method.
from ..bm25 import SETTINGS as BASELINE_SETTINGS
from ..bm25 import _query_expression, prepare as prepare_baseline
from ..passages import make_passage


SETTINGS = {**deepcopy(BASELINE_SETTINGS), "top_k": 16,
            "max_passages_per_article": 6}


def _read_database(path: Path) -> sqlite3.Connection:
    """Read an existing SQLite database without creating or changing a file."""
    database = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    database.row_factory = sqlite3.Row
    return database


def prepare(instance_path: Path) -> dict:
    """Reuse the baseline representation and describe this method's selection policy."""
    result = prepare_baseline(instance_path)
    return {**result, "method": "bm25_capped", "settings": deepcopy(SETTINGS)}


def select_passages(expression: str, instance_path: Path, index_path: Path, *,
                    top_k: int, max_passages_per_article: int) -> list[dict]:
    """Read BM25 order, apply an article cap, and return exact located body slices.

    The 128-word variant also uses this selection step with its own index. There
    is no fixed candidate cutoff: skipped hits cannot prevent later eligible
    articles from filling the result allowance.
    """
    counts = Counter()
    passages = []
    with closing(_read_database(index_path)) as index, \
            closing(_read_database(instance_path / "source.sqlite3")) as sources:
        # FTS5 scores are negative, so ascending order gives the strongest match.
        # The row ID preserves the baseline's reproducible equal-score ordering.
        hits = index.execute(
            "SELECT docid, start_char, end_char FROM passages "
            "WHERE passages MATCH ? ORDER BY bm25(passages), rowid", (expression,)
        )
        for hit in hits:
            # An article is one stored source record, not an entire publisher.
            # Different articles with the same publisher or URL remain distinct.
            docid = hit["docid"]
            if counts[docid] >= max_passages_per_article:
                continue
            document = sources.execute(
                "SELECT body, metadata FROM documents WHERE docid = ?", (docid,)
            ).fetchone()
            passages.append(make_passage(
                document["body"], json.loads(document["metadata"]),
                hit["start_char"], hit["end_char"],
            ))
            counts[docid] += 1
            if len(passages) == top_k:
                break
    return passages


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Retrieve up to sixteen baseline passages while retaining at most six per article."""
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    expression = _query_expression(question)
    if not expression:
        return []
    instance_path = Path(instance_path)
    prepare(instance_path)
    return select_passages(
        expression, instance_path, instance_path / "retrieval" / "bm25" / "index.sqlite3",
        top_k=SETTINGS["top_k"],
        max_passages_per_article=SETTINGS["max_passages_per_article"],
    )

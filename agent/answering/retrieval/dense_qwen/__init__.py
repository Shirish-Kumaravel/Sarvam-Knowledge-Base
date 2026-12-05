"""Prepare independent Qwen passage vectors and retrieve by exact cosine similarity.

Original sources remain unchanged. This method creates only its own index.npz
under the instance's retrieval/dense_qwen directory. No BM25 scores, word-match
filters, approximate search, follow-up searches or reranking participate.
"""

from collections import Counter
from contextlib import closing
from copy import deepcopy
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from uuid import uuid4

import numpy as np

from ....instances.storage import source_summary
from ..passages import make_passage


SETTINGS = {"passage_words": 128, "overlap_words": 32, "top_k": 16,
            "max_passages_per_article": 6, "embedded_fields": ["body"],
            "similarity": "exact-cosine", "minimum_similarity": None}


@lru_cache(maxsize=1)
def _get_encoder():
    """Load Qwen only when this method is actually prepared or searched."""
    from .encoder import QwenEncoder
    return QwenEncoder()


def _read_database(path: Path) -> sqlite3.Connection:
    """Open original source records read-only without creating a missing database."""
    database = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    database.row_factory = sqlite3.Row
    return database


def _ranges(body: str, passage_words: int = 128, overlap_words: int = 32):
    """Cover the complete body with exact word windows, including its final characters."""
    words = list(re.finditer(r"\S+", body))
    start_word = 0
    while start_word < len(words):
        end_word = min(start_word + passage_words, len(words))
        start_char = 0 if start_word == 0 else words[start_word].start()
        end_char = len(body) if end_word == len(words) else words[end_word].start()
        yield start_char, end_char
        if end_word == len(words):
            break
        start_word = end_word - overlap_words


def _checked_vectors(values, count: int, dimensions: int) -> np.ndarray:
    """Require finite, nonzero unit vectors of the declared shape before ranking."""
    vectors = np.asarray(values, dtype=np.float32)
    if vectors.shape != (count, dimensions) or not np.isfinite(vectors).all():
        raise ValueError("Embedding vectors have an invalid shape or nonfinite values")
    if count and not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-3):
        raise ValueError("Embedding vectors must have unit length")
    return vectors


@lru_cache(maxsize=2)
def _load_index(path: str, modified_ns: int) -> dict:
    """Cache a completed immutable index; its modification time invalidates the cache."""
    with np.load(path, allow_pickle=False) as saved:
        record = json.loads(str(saved["record"]))
        vectors = _checked_vectors(saved["vectors"], record["passage_count"],
                                   record["encoder"]["dimensions"])
        docids, starts, ends = saved["docids"], saved["starts"], saved["ends"]
    if not (len(docids) == len(starts) == len(ends) == len(vectors)):
        raise ValueError("Dense passage locations and vectors do not align")
    return {"record": record, "vectors": vectors, "docids": docids,
            "starts": starts, "ends": ends}


def _prepare_index(instance_path: Path, method: str, settings: dict, format_passage=None) -> dict:
    """Share dense index storage while each method owns its embedding text and settings.

    A formatter changes only what is encoded. Stored passage coordinates always
    address the original body, keeping citations and fact scoring unchanged.
    """
    started = time.perf_counter()
    instance_path = Path(instance_path)
    index_path = instance_path / "retrieval" / method / "index.npz"
    encoder = _get_encoder()
    with closing(_read_database(instance_path / "source.sqlite3")) as sources:
        sources.execute("BEGIN")
        summary = source_summary(sources)
        if index_path.exists():
            saved = _load_index(str(index_path), index_path.stat().st_mtime_ns)["record"]
            if (saved["method"] == method and saved["settings"] == settings
                    and saved["corpus_fingerprint"] == summary["corpus_fingerprint"]
                    and saved["encoder"] == encoder.identity):
                return {**deepcopy(saved), "reused": True,
                        "preparation_elapsed_seconds": time.perf_counter() - started}

        # Locations and vector rows share the same stable order: document ID,
        # then passage position. Stable sorting later breaks equal-score ties.
        texts, docids, starts, ends = [], [], [], []
        for document in sources.execute("SELECT docid, body, metadata FROM documents ORDER BY docid"):
            metadata = json.loads(document["metadata"]) if format_passage is not None else None
            for start, end in _ranges(document["body"], settings["passage_words"], settings["overlap_words"]):
                text = document["body"][start:end]
                texts.append(format_passage(text, metadata) if format_passage is not None else text)
                docids.append(document["docid"])
                starts.append(start)
                ends.append(end)
        count, dimensions = len(texts), encoder.identity["dimensions"]
        vectors = np.empty((count, dimensions), dtype=np.float32)
        # Encoding in small outer batches keeps progress visible. The encoder
        # handles GPU batches internally; this is not a search-result limit.
        for offset in range(0, count, 128):
            batch = texts[offset:offset + 128]
            vectors[offset:offset + len(batch)] = _checked_vectors(
                encoder.encode_passages(batch), len(batch), dimensions)
            print(f"{method} preparation: {min(offset + len(batch), count)}/{count} passages", flush=True)
        record = {"method": method, "settings": deepcopy(settings), **summary,
                  "passage_count": count, "encoder": deepcopy(encoder.identity),
                  "index_format": 1, "build_elapsed_seconds": time.perf_counter() - started}
        index_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = index_path.with_name(f".index-{uuid4().hex}.npz")
        try:
            # Publish vectors, locations and identity together, only on success.
            with temporary.open("wb") as stream:
                np.savez(stream, vectors=vectors, docids=np.asarray(docids, dtype=str),
                         starts=np.asarray(starts, dtype=np.int64), ends=np.asarray(ends, dtype=np.int64),
                         record=json.dumps(record))
            os.replace(temporary, index_path)
        finally:
            temporary.unlink(missing_ok=True)
    return {**record, "reused": False,
            "preparation_elapsed_seconds": time.perf_counter() - started}


def _retrieve_index(question: str, instance_path: Path, method: str, settings: dict, prepare_index) -> list[dict]:
    """Share exact cosine ranking and raw-source output across dense representations."""
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if not question.strip():
        return []
    instance_path = Path(instance_path)
    prepared = prepare_index(instance_path)
    if not prepared["passage_count"]:
        return []
    index_path = instance_path / "retrieval" / method / "index.npz"
    index = _load_index(str(index_path), index_path.stat().st_mtime_ns)
    query = _checked_vectors([_get_encoder().encode_query(question)], 1,
                             prepared["encoder"]["dimensions"])[0]
    # Unit-normalized vectors make the dot product equal cosine similarity.
    # Rank all rows: no article can crowd eligible later rows out of a shortlist.
    ranked = np.argsort(-(index["vectors"] @ query), kind="stable")
    counts, passages = Counter(), []
    with closing(_read_database(instance_path / "source.sqlite3")) as sources:
        for row in ranked:
            docid = str(index["docids"][row])
            if counts[docid] >= settings["max_passages_per_article"]:
                continue
            document = sources.execute("SELECT body, metadata FROM documents WHERE docid = ?",
                                       (docid,)).fetchone()
            passages.append(make_passage(document["body"], json.loads(document["metadata"]),
                                         int(index["starts"][row]), int(index["ends"][row])))
            counts[docid] += 1
            if len(passages) == settings["top_k"]:
                break
    return passages


def prepare(instance_path: Path) -> dict:
    """Build/reuse the original body-only representation without metadata prefixes."""
    return _prepare_index(instance_path, "dense_qwen", SETTINGS)


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Return body-only dense matches: top sixteen, maximum six per article."""
    return _retrieve_index(question, instance_path, "dense_qwen", SETTINGS, prepare)

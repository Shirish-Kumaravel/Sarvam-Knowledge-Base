"""Build a body-only mLateOn token-vector index and search every saved passage.

The encoder owns neural inference and MaxSim. This file owns original-text
windows, ragged-vector storage, index reuse and final passage selection. It
never consults benchmark labels, BM25, the Qwen index or source metadata when
scoring. Metadata and exact character locations are attached only to results.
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


METHOD = "late_interaction_mlateon"
SETTINGS = {"passage_words": 128, "overlap_words": 32, "top_k": 16,
            "max_passages_per_article": 6, "embedded_fields": ["body"],
            "similarity": "exact-maxsim", "minimum_similarity": None}


@lru_cache(maxsize=1)
def _get_encoder():
    """Keep one local model resident without loading it merely by importing this method."""
    from .encoder import MLateOnEncoder
    return MLateOnEncoder()


def _read_database(path: Path) -> sqlite3.Connection:
    """Read existing authoritative sources without creating or modifying their store."""
    database = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    database.row_factory = sqlite3.Row
    return database


def _ranges(body: str):
    """Cover the exact body with the same 128-word/32-word-overlap baseline windows."""
    words = list(re.finditer(r"\S+", body))
    start_word = 0
    while start_word < len(words):
        end_word = min(start_word + SETTINGS["passage_words"], len(words))
        start = 0 if start_word == 0 else words[start_word].start()
        end = len(body) if end_word == len(words) else words[end_word].start()
        yield start, end
        if end_word == len(words):
            break
        start_word = end_word - SETTINGS["overlap_words"]


def _checked_vectors(values: np.ndarray, dimensions: int) -> np.ndarray:
    """Validate token-vector payload in bounded blocks without a full float32 copy."""
    vectors = np.asarray(values)
    if vectors.ndim != 2 or vectors.shape[1] != dimensions or vectors.dtype != np.float16:
        raise ValueError("mLateOn token vectors must be a float16 matrix of the declared width")
    for start in range(0, len(vectors), 8192):
        block = vectors[start:start + 8192].astype(np.float32)
        if not np.isfinite(block).all() or not np.allclose(
                np.linalg.norm(block, axis=1), 1, atol=0.005, rtol=0):
            raise ValueError("mLateOn token vectors must be finite and normalized")
    return vectors


@lru_cache(maxsize=1)
def _load_index(path: str, modified_ns: int, size: int) -> dict:
    """Load one immutable index, check ragged alignment, and cache zero-copy passage views."""
    with np.load(path, allow_pickle=False) as saved:
        record = json.loads(str(saved["record"]))
        if record.get("index_format") != 1 or record.get("method") != METHOD:
            raise ValueError("Unrecognised mLateOn index format")
        count, dimensions = record["passage_count"], record["encoder"]["dimensions"]
        if type(count) is not int or count < 0 or dimensions != 128:
            raise ValueError("Invalid mLateOn passage count or token-vector width")
        vectors = _checked_vectors(saved["vectors"], dimensions)
        offsets = saved["offsets"]
        docids, starts, ends = saved["docids"], saved["starts"], saved["ends"]
    if (offsets.ndim != 1 or offsets.dtype.kind != "i"
            or len(offsets) != count + 1 or offsets[0] != 0
            or offsets[-1] != len(vectors) or (np.diff(offsets) <= 0).any()
            or len(vectors) != record["token_count"]):
        raise ValueError("mLateOn passage offsets do not align with token vectors")
    if (any(array.ndim != 1 or len(array) != count for array in (docids, starts, ends))
            or docids.dtype.kind != "U" or starts.dtype.kind not in "iu"
            or ends.dtype.kind not in "iu" or (starts < 0).any() or (ends <= starts).any()):
        raise ValueError("mLateOn source locations do not align with passages")
    # These slices share the one stored token matrix. No padded corpus or
    # second full matrix is created when a new question is scored.
    passage_vectors = [vectors[int(offsets[i]):int(offsets[i + 1])] for i in range(count)]
    return {"record": record, "vectors": vectors, "offsets": offsets,
            "passage_vectors": passage_vectors, "docids": docids,
            "starts": starts, "ends": ends}


def _index(path: Path) -> dict:
    """Invalidate the loaded representation when its published file changes."""
    stat = path.stat()
    return _load_index(str(path), stat.st_mtime_ns, stat.st_size)


def prepare(instance_path: Path) -> dict:
    """Build or reuse this method's body-only index without rewriting original sources."""
    started = time.perf_counter()
    instance_path = Path(instance_path)
    index_path = instance_path / "retrieval" / METHOD / "index.npz"
    encoder = _get_encoder()
    with closing(_read_database(instance_path / "source.sqlite3")) as sources:
        sources.execute("BEGIN")
        summary = source_summary(sources)
        if index_path.exists():
            previous = _index(index_path)["record"]
            if (previous["settings"] == SETTINGS and previous["encoder"] == encoder.identity
                    and previous["corpus_fingerprint"] == summary["corpus_fingerprint"]):
                return {**deepcopy(previous), "reused": True,
                        "preparation_elapsed_seconds": time.perf_counter() - started}

        texts, docids, starts, ends = [], [], [], []
        for document in sources.execute("SELECT docid, body FROM documents ORDER BY docid"):
            for start, end in _ranges(document["body"]):
                texts.append(document["body"][start:end])
                docids.append(document["docid"])
                starts.append(start)
                ends.append(end)

        # Passage rows stay in source-ID/position order even if the encoder
        # internally sorts a batch by length. That order breaks score ties.
        pieces, offsets = [], [0]
        for start in range(0, len(texts), 128):
            batch = texts[start:start + 128]
            encoded = encoder.encode_passages(batch)
            if len(encoded) != len(batch):
                raise ValueError("mLateOn returned the wrong number of passages")
            for value in encoded:
                vector = _checked_vectors(value, encoder.identity["dimensions"])
                if not len(vector):
                    raise ValueError("Every mLateOn passage needs at least one token vector")
                pieces.append(vector)
                offsets.append(offsets[-1] + len(vector))
            print(f"{METHOD} preparation: {min(start + len(batch), len(texts))}/{len(texts)} passages", flush=True)
        vectors = np.concatenate(pieces) if pieces else np.empty((0, 128), dtype=np.float16)
        record = {"method": METHOD, "settings": deepcopy(SETTINGS), **summary,
                  "passage_count": len(texts), "token_count": len(vectors),
                  "encoder": deepcopy(encoder.identity), "index_format": 1,
                  "vector_payload_bytes": vectors.nbytes,
                  "build_elapsed_seconds": time.perf_counter() - started}
        index_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = index_path.with_name(f".index-{uuid4().hex}.npz")
        try:
            # Replace the completed artifact only after all encoding and writing
            # succeeds. Failed work never destroys a previous usable index.
            with temporary.open("wb") as stream:
                np.savez(stream, vectors=vectors, offsets=np.asarray(offsets, dtype=np.int64),
                         docids=np.asarray(docids, dtype=str), starts=np.asarray(starts, dtype=np.int64),
                         ends=np.asarray(ends, dtype=np.int64), record=json.dumps(record))
            os.replace(temporary, index_path)
        finally:
            temporary.unlink(missing_ok=True)
        # Reading and validating the published payload belongs to preparation,
        # not to the first timed question. Drop construction copies first.
        pieces.clear()
        del vectors
        _index(index_path)
    return {**deepcopy(record), "reused": False,
            "preparation_elapsed_seconds": time.perf_counter() - started}


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Rank every body passage by MaxSim, then return sixteen with cap six per article."""
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if not question.strip():
        return []
    instance_path = Path(instance_path)
    prepared = prepare(instance_path)
    if not prepared["passage_count"]:
        return []
    index = _index(instance_path / "retrieval" / METHOD / "index.npz")
    encoder = _get_encoder()
    query = _checked_vectors(encoder.encode_query(question), encoder.identity["dimensions"])
    if not len(query):
        raise ValueError("The mLateOn question has no token vectors")
    scores = np.asarray(encoder.score(query, index["passage_vectors"]), dtype=np.float32)
    if scores.shape != (prepared["passage_count"],) or not np.isfinite(scores).all():
        raise ValueError("mLateOn returned invalid passage scores")
    ranked = np.argsort(-scores, kind="stable")
    counts, passages = Counter(), []
    with closing(_read_database(instance_path / "source.sqlite3")) as sources:
        for row in ranked:
            docid = str(index["docids"][row])
            if counts[docid] >= SETTINGS["max_passages_per_article"]:
                continue
            document = sources.execute("SELECT body, metadata FROM documents WHERE docid = ?",
                                       (docid,)).fetchone()
            if document is None:
                raise ValueError("A saved mLateOn passage has no matching source document")
            passages.append(make_passage(document["body"], json.loads(document["metadata"]),
                                         int(index["starts"][row]), int(index["ends"][row])))
            counts[docid] += 1
            if len(passages) == SETTINGS["top_k"]:
                break
    return passages

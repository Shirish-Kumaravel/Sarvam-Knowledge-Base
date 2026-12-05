"""Test a question-side evidence instruction with the unchanged body-only index.

This method owns only its alternative question encoding and result selection.
The existing dense_qwen model instance and passage vectors are reused without
changing their settings, saved identity, query prompt or source files.
"""

from collections import Counter
from copy import deepcopy
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from .. import dense_qwen as body_search
from ..dense_qwen.encoder import BATCH_SIZE, MAX_TOKENS
from ..passages import make_passage


QUERY_INSTRUCTION = (
    "Given a multi-part question, retrieve passages that help verify or refute "
    "one or more of its factual conditions."
)
QUERY_PROMPT = f"Instruct: {QUERY_INSTRUCTION}\nQuery:"
SETTINGS = {**deepcopy(body_search.SETTINGS), "query_instruction": QUERY_INSTRUCTION}
METHOD = "dense_qwen_evidence_query"


def _encode_query(question: str) -> np.ndarray:
    """Encode the entire question with an explicit prompt override, without mutation."""
    encoder = body_search._get_encoder()
    # This override applies to this call only. In particular, do not modify
    # model.prompts or the baseline encoder's identity/query-prompt constant.
    tokens = encoder.model.tokenizer(QUERY_PROMPT + question, truncation=False)["input_ids"]
    if len(tokens) > MAX_TOKENS:
        raise ValueError("An embedding input exceeds Qwen's token window; no text was truncated")
    vectors = encoder.model.encode(
        [question], prompt=QUERY_PROMPT, batch_size=BATCH_SIZE,
        show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=False,
    ).astype(np.float32)
    if vectors.shape != (1, encoder.identity["dimensions"]) or not np.isfinite(vectors).all():
        raise ValueError("Qwen returned invalid question embeddings")
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or (lengths <= 0).any():
        raise ValueError("Qwen returned zero or invalid question embeddings")
    return (vectors / lengths)[0]


def prepare(instance_path: Path) -> dict:
    """Reuse baseline passage preparation and describe the separate question policy."""
    baseline = body_search.prepare(instance_path)
    # Passage identity remains exactly the identity written by dense_qwen.
    # The alternative question prompt is separately recorded, so a question-
    # only experiment cannot invalidate or rebuild compatible document vectors.
    return {
        "method": METHOD, "settings": deepcopy(SETTINGS),
        "document_count": baseline["document_count"],
        "corpus_fingerprint": baseline["corpus_fingerprint"],
        "passage_count": baseline["passage_count"],
        "passage_encoder": deepcopy(baseline["encoder"]),
        "passage_index_method": "dense_qwen",
        "query_policy": {"instruction": QUERY_INSTRUCTION, "prompt": QUERY_PROMPT,
                         "question_text": "unchanged", "normalization": "l2-float32"},
        "reused": baseline["reused"],
        "preparation_elapsed_seconds": baseline["preparation_elapsed_seconds"],
    }


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Rank unchanged body vectors using the new question vector; select sixteen/six."""
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if not question.strip():
        return []
    instance_path = Path(instance_path)
    prepared = prepare(instance_path)
    if not prepared["passage_count"]:
        return []
    index_path = instance_path / "retrieval/dense_qwen/index.npz"
    index = body_search._load_index(str(index_path), index_path.stat().st_mtime_ns)
    query = body_search._checked_vectors([_encode_query(question)], 1,
                                         prepared["passage_encoder"]["dimensions"])[0]
    ranked = np.argsort(-(index["vectors"] @ query), kind="stable")
    counts, passages = Counter(), []
    with closing(body_search._read_database(instance_path / "source.sqlite3")) as sources:
        for row in ranked:
            docid = str(index["docids"][row])
            if counts[docid] >= SETTINGS["max_passages_per_article"]:
                continue
            document = sources.execute("SELECT body, metadata FROM documents WHERE docid = ?",
                                       (docid,)).fetchone()
            passages.append(make_passage(document["body"], json.loads(document["metadata"]),
                                         int(index["starts"][row]), int(index["ends"][row])))
            counts[docid] += 1
            if len(passages) == SETTINGS["top_k"]:
                break
    return passages

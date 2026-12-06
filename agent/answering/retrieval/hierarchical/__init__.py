"""Expose a standalone hierarchical surface through the existing retrieval API.

prepare() uses Cisco only for source-derived section descriptions, then builds
local article/section matching representations. retrieve() only reads a ready
index: one original question, one local encoding, no query-time LLM call. The
ordinary agent's selected hybrid and all earlier representations stay intact.
"""

from copy import deepcopy
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

from .. import late_interaction_mlateon
from . import index, preparation, search


METHOD = "hierarchical"
SETTINGS = {
    "representation_version": 1,
    "max_articles": 6,
    "max_sections_per_article": 5,
    "articles_per_route": 8,
    "rrf_k": 10,
    "node_weights": {"bm25": 2.0, "mlateon": 1.0},
    "article_route_weights": {"directory": 1.0, "best_section": 1.0},
    "max_input_tokens": 7000,
    "budget_counter": "local-mlateon-tokenizer-proxy",
    "encoder_max_tokens": 8192,
    "max_section_words": 800,
    "max_description_words": 80,
    "max_label_words": 16,
    "preparation_batch_words": 2000,
    "preparation_batch_blocks": 24,
    "preparation_output_tokens": 4096,
    "preparation_provider": "cisco",
}
# Include the actual generation instructions/schema, not just a manually named
# version, when deciding whether completed generated representations still fit.
SETTINGS["preparation_prompt_sha256"] = hashlib.sha256(json.dumps(
    preparation.build_messages({}, [], SETTINGS), ensure_ascii=False,
    sort_keys=True).encode("utf-8")).hexdigest()


def _get_encoder():
    """Reuse the already installed local model and its resident process cache."""
    return late_interaction_mlateon._get_encoder()


@lru_cache(maxsize=1)
def _get_tokenizer():
    """Load the existing local tokenizer without a download or additional dependency."""
    from tokenizers import Tokenizer
    from ..late_interaction_mlateon.encoder import MODEL_PATH
    return Tokenizer.from_file(str(MODEL_PATH / "tokenizer.json"))


def _count_tokens(messages: list[dict]) -> int:
    """Estimate complete answering-input size with an explicitly labelled local proxy.

    This is not the answering provider's tokenizer. The benchmark still records
    actual API-reported input tokens; local counts are only a selection bound.
    """
    return len(_get_tokenizer().encode(json.dumps(messages, ensure_ascii=False)).ids)


def prepare(instance_path: Path) -> dict:
    """Build or reuse this surface while leaving ingestion and the default method alone."""
    started = time.perf_counter()
    instance_path = Path(instance_path)
    encoder = _get_encoder()
    existing = index.find_existing(instance_path, SETTINGS, encoder.identity)
    if existing is not None:
        return {**deepcopy(existing), "settings": deepcopy(SETTINGS), "reused": True,
                "preparation_elapsed_seconds": time.perf_counter() - started}
    prepared = preparation.prepare_sections(instance_path, settings=deepcopy(SETTINGS))
    record = index.build_index(instance_path, prepared, SETTINGS, encoder, _get_tokenizer())
    return {**record, "reused": False,
            "preparation_elapsed_seconds": time.perf_counter() - started}


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Choose all answer evidence from the prepared hierarchy, without calling an LLM."""
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if not question.strip():
        return []
    instance_path = Path(instance_path)
    encoder = _get_encoder()
    prepared = index.find_existing(instance_path, SETTINGS, encoder.identity)
    if prepared is None:
        raise ValueError("Prepare the hierarchical surface for the current sources before retrieval")
    loaded = index.load_index(instance_path)
    directories, sections = index.rank_nodes(question, instance_path, loaded, encoder, SETTINGS)
    parents = {sid: section["docid"] for sid, section in loaded["sections"].items()}
    # Metadata-only/blank sources have no evidence and cannot consume one of
    # the six article slots, even if their metadata happens to match the query.
    with_sections = set(parents.values())
    directories = [docid for docid in directories if docid in with_sections]
    articles = search.rank_articles(
        directories, sections, parents, articles_per_route=SETTINGS["articles_per_route"],
        max_articles=SETTINGS["max_articles"], rrf_k=SETTINGS["rrf_k"])
    originals = index.source_articles(instance_path, articles, loaded)
    return search.select_evidence(
        question, articles, sections, loaded["sections"], originals, _count_tokens,
        max_sections_per_article=SETTINGS["max_sections_per_article"],
        max_input_tokens=SETTINGS["max_input_tokens"])

"""Plan source-linked requirements once, then retrieve their original evidence.

The new method reuses the flat hybrid's indexes and relevance ranking. A single
question-only model call defines independent needs before any search result is
seen. All branches are evaluated in one fixed retrieval phase; local encoder
work is serial on the shared GPU. No answer-guided follow-up search is used.
"""

from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import time

from .. import hybrid_bm25_mlateon as baseline
from ..passages import make_passage
from . import planning, search


METHOD = "planned_hybrid"
SETTINGS = {
    "planner": "one-question-only-source-linked-requirements-call",
    "planning_provider": "configured-provider-cisco-for-this-experiment",
    "planning_max_output_tokens": 1536,
    "max_requirements": 6,
    "candidate_pool_per_method_per_requirement": 100,
    "weights": {"bm25": 2.0, "mlateon": 1.0},
    "rrf_k": 10,
    "selection": "original-hybrid-first-then-round-robin-requirements",
    "invalid_plan_policy": "original-question-hybrid-without-retry",
    "source_filter": "exact-canonical-publisher-before-branch-limit",
    "top_k": 16,
    "max_passages_per_article": 6,
    "passage_words": 128,
    "overlap_words": 32,
    "embedded_fields": ["body"],
}


def prepare(instance_path: Path) -> dict:
    """Reuse both original indexes and load only a small in-memory metadata catalogue."""
    started = time.perf_counter()
    expected = {"candidate_pool_per_method": 100, "weights": {"bm25": 2.0, "mlateon": 1.0},
                "rrf_k": 10, "passage_words": 128, "overlap_words": 32}
    if any(baseline.SETTINGS[key] != value for key, value in expected.items()):
        raise ValueError("The underlying hybrid differs from the declared reference settings")
    record = baseline.prepare(Path(instance_path))
    metadata = search.catalogue(Path(instance_path))
    return {
        **record, "method": METHOD, "settings": deepcopy(SETTINGS),
        "publisher_count": len(metadata["publishers"]),
        "document_embedding_calls": 0, "preparation_generation_calls": 0,
        "preparation_elapsed_seconds": time.perf_counter() - started,
    }


def _candidate_queues(question: str, instance_path: Path, plan: dict, metadata: dict) -> list[dict]:
    """Keep the full-question branch and one independently ranked queue per valid need."""
    queues = [{"label": "original-question-hybrid", "requirement": None,
               "rows": search.rank_original(question, instance_path)}]
    for number, requirement in enumerate(plan["requirements"], 1):
        queues.append({"label": f"requirement-{number}", "requirement": deepcopy(requirement),
                       "rows": search.rank_requirement(requirement, instance_path, metadata)})
    return queues


def retrieve(question: str, instance_path: Path) -> list[dict]:
    """Keep the shared list-of-passages API for direct retrieval callers."""
    return retrieve_with_details(question, instance_path)["passages"]


def retrieve_with_details(question: str, instance_path: Path) -> dict:
    """Return the same passages plus the existing plan for normal query logging.

    Planning latency belongs to retrieval latency because the call occurs
    inside this operation. Carrying the request, reply and usage into the common
    workflow makes API/CLI records self-contained, without a second planner call.
    A structurally invalid/failed plan leaves only the original hybrid queue.
    """
    if not isinstance(question, str):
        raise ValueError("The question must be a string")
    if not question.strip():
        return {"passages": [], "diagnostics": None}
    instance_path = Path(instance_path)
    prepared = prepare(instance_path)
    if not prepared["passage_count"]:
        return {"passages": [], "diagnostics": None}
    metadata = search.catalogue(instance_path)
    plan = planning.plan_question(question, metadata["publishers"])
    queues = _candidate_queues(question, instance_path, plan, metadata)
    rows = search.select_rows([queue["rows"] for queue in queues],
                              top_k=SETTINGS["top_k"],
                              max_passages_per_article=SETTINGS["max_passages_per_article"])
    passages = []
    with closing(baseline.mlate_search._read_database(instance_path / "source.sqlite3")) as sources:
        for docid, start, end in rows:
            source = sources.execute("SELECT body,metadata FROM documents WHERE docid=?", (docid,)).fetchone()
            if source is None:
                raise ValueError("A selected planned passage has no matching source document")
            passages.append(make_passage(source["body"], json.loads(source["metadata"]), start, end))
    return {"passages": passages, "diagnostics": plan}

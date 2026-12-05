"""Read this benchmark's local MultiHop-RAG files and adapt public agent inputs.

corpus.json contains all original articles; MultiHopRAG.json contains 50 complete
original question records. Articles become the agent's {body, metadata} records.
Queries become {question_index, question} records numbered within this file;
reference answers and evidence labels never leave this data boundary. All data
is read from this benchmark folder; no other benchmark module is imported.
"""

import hashlib
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
METADATA_FIELDS = ("title", "author", "source", "published_at", "category", "url")


def _read_records(data_dir: Path, filename: str, manifest: dict) -> list[dict]:
    """Verify downloaded bytes and record count before any agent instance is created."""
    content = (data_dir / filename).read_bytes()
    expected = manifest["files"][filename]
    if hashlib.sha256(content).hexdigest() != expected["sha256"]:
        raise ValueError(f"{filename} does not match its pinned SHA-256 hash")
    records = json.loads(content)
    if (not isinstance(records, list) or len(records) != expected["records"]
            or any(not isinstance(record, dict) for record in records)):
        raise ValueError(f"{filename} does not match its recorded JSON structure and count")
    return records


def _prepare_article(article: dict, index: int) -> dict:
    """Separate the original article body from all six source metadata fields."""
    for field in ("title", "source", "published_at", "category", "url", "body"):
        if not isinstance(article.get(field), str):
            raise ValueError(f"Corpus article {index} must have a string {field}")
    if article.get("author") is not None and not isinstance(article["author"], str):
        raise ValueError(f"Corpus article {index} author must be a string or null")

    # Ingestion stores source records, rather than formatting search context.
    # Keep the body exact and preserve metadata values, including null authors.
    # A future search representation can decide how to use these fields.
    metadata = {field: article.get(field) for field in METADATA_FIELDS}
    return {"body": article["body"], "metadata": metadata}


def load_dataset(data_dir: Path = DATA_DIR) -> tuple[list[dict], list[dict], dict]:
    """Return all adapted articles, question-only records in public order, and provenance."""
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    articles = _read_records(data_dir, "corpus.json", manifest)
    raw_questions = _read_records(data_dir, "MultiHopRAG.json", manifest)

    documents = [_prepare_article(article, index) for index, article in enumerate(articles, 1)]
    questions = []
    for index, record in enumerate(raw_questions, 1):
        if not isinstance(record.get("query"), str) or not record["query"].strip():
            raise ValueError(f"Benchmark question {index} must have a non-empty query string")
        # Only the query crosses into asking. Its reference answer, question type,
        # and evidence_list remain in the unchanged benchmark data file.
        questions.append({"question_index": index, "question": record["query"]})
    return documents, questions, manifest


def load_references(data_dir: Path = DATA_DIR) -> list[dict]:
    """Load verified benchmark labels for scoring, separately from agent inputs."""
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    references = _read_records(data_dir, "MultiHopRAG.json", manifest)
    for index, record in enumerate(references, 1):
        if (not isinstance(record.get("query"), str) or not record["query"].strip()
                or not isinstance(record.get("answer"), str)
                or not isinstance(record.get("question_type"), str)
                or not isinstance(record.get("evidence_list"), list)):
            raise ValueError(f"Benchmark reference {index} has an invalid answer or evidence shape")
        for evidence in record["evidence_list"]:
            if (not isinstance(evidence, dict) or not isinstance(evidence.get("url"), str)
                    or not evidence["url"] or not isinstance(evidence.get("fact"), str)
                    or not evidence["fact"].strip()):
                raise ValueError(f"Benchmark reference {index} has invalid source evidence")
    return references

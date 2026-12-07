"""Exercise saved-result audits with real source verification and no model/network work."""

from copy import deepcopy
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent.answering.retrieval import make_passage

audit = importlib.import_module("benchmarking-engine.MultihopRAG_50.citation_audit")


class CitationAuditTests(unittest.TestCase):
    """Keep original run artifacts intact and never confuse citations with source count."""

    def setUp(self):
        """Supply a tiny pinned corpus and forbid model calls or benchmark questions."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.documents = [{"body": text, "metadata": {"url": url, "source": "Same publisher"}}
                          for text, url in [("First fact.", "https://example.test/a"),
                                            ("Second fact.", "https://example.test/b")]]
        self.passages = [make_passage(d["body"], d["metadata"], 0, len(d["body"]))
                         for d in self.documents]
        self.manifest = {"files": {"corpus.json": {"sha256": "pinned-corpus"}}}
        loader = patch.object(audit, "load_dataset", return_value=(self.documents, [], self.manifest))
        loader.start()
        self.addCleanup(loader.stop)
        for name in ("llm_provider.call_llm", "agent.KnowledgeAgent.ask",
                     "socket.socket.connect", "socket.socket.connect_ex"):
            guard = patch(name, side_effect=AssertionError("No models, network or reruns allowed"))
            guard.start()
            self.addCleanup(guard.stop)

    def response(self, index=1, answer="Both facts.[1][2]"):
        """Build a raw saved answer whose two cited articles share one publisher."""
        citations = ({f"[{i}]": p["metadata"] for i, p in enumerate(self.passages, 1)}
                     if answer is not None else {})
        return {"question_index": index, "question": "What happened?", "response": {
            "status": "completed", "answer": json.dumps({"answer": answer, "citations": citations}),
            "context": [{"role": "search", "results": self.passages}]}}

    def save_run(self, name, rows, **changes):
        """Create historical-looking records, including files the audit must never rewrite."""
        directory = self.root / name
        directory.mkdir(parents=True)
        info = {"status": "completed", "dataset": deepcopy(self.manifest),
                "retrieval": {"method": "saved_method"}, **changes}
        (directory / "run.json").write_text(json.dumps(info))
        (directory / "responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (directory / "scores.jsonl").write_text("Cached judgements must remain untouched.\n")
        (directory / "report.md").write_text("Original report.\n")
        return directory

    def test_audit_reuses_checks_and_preserves_saved_results(self):
        """Count real articles, include partial runs, and exclude simulations or unknown corpora."""
        malformed = self.response(3)
        malformed["response"]["answer"] = "invalid JSON"
        complete = self.save_run("completed", [self.response(), self.response(2, None), malformed])
        self.save_run("partial", [self.response()], status="interrupted")
        self.save_run("demo", [self.response()], simulation={"agent_responses": True})
        self.save_run("different-corpus", [self.response()], dataset={})
        original = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        result = audit.audit_saved_runs(self.root)
        self.assertEqual((result["model_calls"], result["benchmark_reruns"]), (0, 0))
        self.assertEqual(len(result["runs"]), 2)
        self.assertEqual(len(result["excluded"]), 2)
        row = next(r for r in result["runs"] if r["source_run"] == complete.name)
        self.assertEqual(row["summary"]["distinct_document_distribution"], {2: 1})
        self.assertEqual(row["summary"]["abstention_count"], 1)
        self.assertEqual(row["summary"]["unassessable_response_count"], 1)
        self.assertTrue(all(path.read_bytes() == before for path, before in original.items()))
        output = Path(result["output_dir"])
        self.assertTrue(json.loads((output / "preservation.json").read_text())["original_files_unchanged"])
        self.assertEqual(len((output / "questions.jsonl").read_text().splitlines()), 4)
        report = (output / "report.md").read_text()
        self.assertIn("Question-level checks", report)
        self.assertIn("Unassessable", report)
        self.assertIn("do not establish semantic claim support", report)

    def test_invalid_or_unused_citations_do_not_add_documents(self):
        """Reuse the actual pointer checker rather than merely counting metadata entries."""
        saved = self.response(answer="First.[1]")
        result = audit.audit_response(saved, self.documents)
        self.assertEqual(result["distinct_cited_document_count"], 1)
        self.assertTrue(result["issues"])
        parsed = json.loads(saved["response"]["answer"])
        parsed["citations"]["[1]"]["location"]["document_sha256"] = "wrong"
        saved["response"]["answer"] = json.dumps(parsed)
        self.assertEqual(audit.audit_response(saved, self.documents)["distinct_cited_document_count"], 0)


if __name__ == "__main__":
    unittest.main()

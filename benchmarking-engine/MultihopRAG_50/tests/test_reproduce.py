"""Check cached-judge binding, input tampering and dependency-free saved-result replay."""

from copy import deepcopy
from importlib import import_module
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

replay = import_module("benchmarking-engine.MultihopRAG_50.reproduce")


class ReproductionTests(unittest.TestCase):
    """Use real scoring and source verification while allowing only a cached judgement."""

    def setUp(self):
        """Create one saved two-document answer without touching project runtime data."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "original"
        self.source.mkdir()
        self.documents = [{"body": body, "metadata": {"url": url}}
                          for body, url in [("The launch was Tuesday.", "https://example.test/a"),
                                            ("It happened after Monday.", "https://example.test/b")]]
        self.reference = {"query": "When was the launch?", "answer": "Tuesday", "question_type": "inference_query",
                          "evidence_list": [{"url": d["metadata"]["url"], "fact": d["body"]}
                                            for d in self.documents]}
        provenance = import_module("benchmarking-engine.MultihopRAG_50.provenance")
        passages = [{"text": d["body"], "metadata": {"source": d["metadata"], "location": {
            "document_sha256": provenance.document_fingerprint(d), "start_char": 0, "end_char": len(d["body"])}}}
            for d in self.documents]
        raw = json.dumps({"answer": "Tuesday.[1][2]", "citations": {
            "[1]": passages[0]["metadata"], "[2]": passages[1]["metadata"]}})
        self.response = {"question_index": 1, "question": self.reference["query"], "response": {
            "status": "completed", "answer": raw, "context": [{"role": "search", "results": passages}],
            "stats": {"input_tokens": 10, "retrieval_elapsed_seconds": .02}}}
        decision = {"answer_correct": True, "answer_reason": "Matches the reference."}
        payload = {"question": self.reference["query"], "agent_answer": "Tuesday.[1][2]", "reference_answer": "Tuesday"}
        cached = {"status": "completed", "messages": [{"role": "user", "content": json.dumps(payload)}],
                  "raw_response": json.dumps(decision), "result": decision}
        with patch.object(replay.scoring, "judge_response", return_value=cached):
            score = replay.scoring.score_response(self.reference["query"], self.response["response"],
                                                   self.reference, self.documents)
        self.score = {"question_index": 1, "question": self.reference["query"], **score}
        records = {"run.json": {"benchmark": "Fixture", "status": "completed", "run_id": "fixture",
                                "question_count": 1, "question_indices": [1], "retrieval": {"method": "fixture"}},
                   "summary.json": replay.scoring.summarize_scores([self.score], [self.reference])}
        for name, value in records.items():
            (self.source / name).write_text(json.dumps(value))
        (self.source / "responses.jsonl").write_text(json.dumps(self.response) + "\n")
        (self.source / "scores.jsonl").write_text(json.dumps(self.score) + "\n")

    def test_replay_recomputes_metrics_without_modifying_saved_inputs(self):
        """A saved reply rebuilds the same scores plus readable reports, without live imports."""
        before = {p: p.read_bytes() for p in self.source.iterdir()}
        with patch.dict("sys.modules", {"llm_provider": None, "agent": None}), \
                patch("socket.socket.connect", side_effect=AssertionError("Offline only")):
            result = replay._replay_run(self.source, self.root / "rebuilt", self.documents, [self.reference])
        self.assertEqual(result["cached_judgements"], 1)
        self.assertEqual(result["summary"]["answer_accuracy"], 1)
        self.assertEqual(result["summary"]["cited_documents"]["mean"], 2)
        self.assertTrue((self.root / "rebuilt/report.md").is_file())
        self.assertTrue(all(p.read_bytes() == value for p, value in before.items()))

    def test_cached_judge_rejects_mismatched_inputs_and_changed_decisions(self):
        """A historical boolean cannot be reused for a different answer or reference."""
        with self.assertRaises(ValueError):
            replay._cached_judge(self.score, self.reference["query"], "Wednesday", "Tuesday")
        changed = deepcopy(self.score)
        changed["judge"]["result"]["answer_correct"] = False
        with self.assertRaises(ValueError):
            replay._cached_judge(changed, self.reference["query"], "Tuesday.[1][2]", "Tuesday")

    def test_published_metric_drift_is_not_silently_accepted(self):
        """A changed source or metric must fail rather than publish a matching-looking table."""
        with self.assertRaises(ValueError):
            replay._verify_summary({"overall": {"answer_accuracy": .5}}, {"overall": {"answer_accuracy": 1.}})

    def test_comparison_keeps_unmeasured_retrieval_and_usage_as_unknown(self):
        """Answer-only replays must not acquire invented retrieval-time measurements."""
        summary = replay.scoring.summarize_scores([self.score], [self.reference])["overall"]
        summary["retrieval"]["mean_retrieval_elapsed_seconds"] = None
        summary["input_tokens"]["mean"] = None
        output = self.root / "comparison.md"
        replay._comparison(output, [{"method": "saved-answer replay", "summary": summary,
                                    "report": "recomputed/example/report.md"}])
        text = output.read_text()
        self.assertIn("| N/A | N/A |", text)
        self.assertNotIn("0.000 s", text)

    def test_archive_hash_and_unsafe_paths_are_rejected(self):
        """Only the pinned archive's named regular files may be extracted."""
        archive = self.root / "results.tar.gz"
        with tarfile.open(archive, "w:gz") as saved:
            member = tarfile.TarInfo("../outside.txt")
            member.size = 4
            saved.addfile(member, io.BytesIO(b"data"))
        manifest = {"archive": {"file": archive.name, "sha256": "incorrect"}, "replay_inputs": {},
                    "files": {"../outside.txt": {"bytes": 4, "sha256": "unused"}}}
        with self.assertRaises(ValueError):
            replay._verify_package(self.root, manifest)
        with self.assertRaises(ValueError):
            replay._extract(self.root, manifest, self.root / "extracted")
        self.assertFalse((self.root / "outside.txt").exists())

    def test_existing_artifacts_are_reused_without_overwriting_conflicts(self):
        """Restoring a bundle preserves existing bytes and modification times."""
        archive = self.root / "results.tar.gz"
        payload = b"Original saved output."
        destination = self.root / "restored"
        destination.mkdir()
        target = destination / "answer.txt"
        target.write_bytes(payload)
        before = target.stat().st_mtime_ns
        with tarfile.open(archive, "w:gz") as saved:
            member = tarfile.TarInfo("answer.txt")
            member.size = len(payload)
            saved.addfile(member, io.BytesIO(payload))
        manifest = {"archive": {"file": archive.name}, "files": {
            "answer.txt": {"bytes": len(payload), "sha256": replay._digest(target)}}}
        replay._extract(self.root, manifest, destination)
        self.assertEqual(target.read_bytes(), payload)
        self.assertEqual(target.stat().st_mtime_ns, before)
        target.write_bytes(b"Different existing output.")
        with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
            replay._extract(self.root, manifest, destination)
        self.assertEqual(target.read_bytes(), b"Different existing output.")


if __name__ == "__main__":
    unittest.main()

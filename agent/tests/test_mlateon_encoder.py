"""Exercise mLateOn safeguards without loading weights or using the GPU.

Tiny fake model/tokenizer objects preserve variable token lengths and expose
truncation, marker, identity and scoring errors. Real CPU tensor arithmetic is
used only to check the exact MaxSim contract.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from agent.answering.retrieval.late_interaction_mlateon import encoder


class FakeModel:
    """Mimic prompt-aware ragged outputs without learned weights or GPU execution."""

    def __init__(self):
        """Expose the same validated checkpoint settings and record encoding text."""
        self.prompts = deepcopy(encoder.PROMPTS)
        self.similarity_fn_name = "maxsim"
        self.backbone = SimpleNamespace(
            query_length=8192, document_length=8192, query_expansion=None,
            auto_model=SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa")))
        normalizer = type("Normalize", (), {})()
        normalizer.module_input_name = "token_embeddings"
        mask = type("MultiVectorMask", (), {})()
        mask.skiplist_words = []
        self.modules = [self.backbone, normalizer, mask]
        self.vocabulary = {}
        self.calls = []
        self.truncate_at = None
        self.fixed_width = None
        self.corrupt_ids = False
        self.last_score_kwargs = None

    def __getitem__(self, index):
        """Expose the backbone in the position expected by Sentence Transformers."""
        return self.modules[index]

    def __iter__(self):
        """Expose restored masking and token normalization modules."""
        return iter(self.modules)

    def parameters(self):
        """Describe a half-precision GPU model without allocating one."""
        return iter([SimpleNamespace(dtype=torch.float16, device="mps:0")])

    def to(self, **kwargs):
        """Record explicit device/precision placement without using the GPU."""
        self.to_kwargs = kwargs
        return self

    def eval(self):
        """Provide the inference-mode construction chain."""
        return self

    def tokenizer(self, texts, **kwargs):
        """Assign stable toy IDs to markers and every whitespace-separated word."""
        rows = []
        for text in texts:
            tokens = ["CLS", *text.split(), "SEP"]
            rows.append([self.vocabulary.setdefault(token, len(self.vocabulary) + 1)
                         for token in tokens])
        return {"input_ids": rows}

    def preprocess(self, texts, prompt, task):
        """Pad to actual width, with optional corruption to simulate loader mistakes."""
        rows = self.tokenizer([prompt + text for text in texts])["input_ids"]
        if self.truncate_at:
            rows = [row[:self.truncate_at] for row in rows]
        width = self.fixed_width or max(map(len, rows))
        ids = torch.zeros((len(rows), width), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = torch.tensor(row)
            mask[i, :len(row)] = 1
        if self.corrupt_ids:
            ids[0, -1] += 1
        return {"input_ids": ids, "attention_mask": mask}

    def _encode(self, texts, task, **kwargs):
        """Return one deterministic normalized vector per actual input token."""
        self.calls.append({"task": task, "texts": list(texts), "kwargs": kwargs})
        rows = self.tokenizer([self.prompts[task] + text for text in texts])["input_ids"]
        output = []
        for row in rows:
            values = np.zeros((len(row), 128), dtype=np.float16)
            values[:, 0] = 1
            output.append(values)
        return output

    def encode_document(self, texts, **kwargs):
        """Route body passages through the document task."""
        return self._encode(texts, "document", **kwargs)

    def encode_query(self, texts, **kwargs):
        """Route a complete question through the query task."""
        return self._encode(texts, "query", **kwargs)

    def similarity(self, queries, documents, **kwargs):
        """Calculate exact MaxSim on CPU while recording requested GPU chunking."""
        self.last_score_kwargs = kwargs
        return torch.stack([torch.stack([(query.float() @ document.float().T)
                                          .max(dim=1).values.sum() for document in documents])
                            for query in queries])


class MLateOnEncoderTests(unittest.TestCase):
    """Protect full-input handling, output format and the exact scoring operation."""

    def setUp(self):
        """Substitute just model execution; use the real encoder methods."""
        self.encoder = object.__new__(encoder.MLateOnEncoder)
        self.encoder.model = FakeModel()
        self.encoder._torch = SimpleNamespace(
            float16=torch.float16, from_numpy=torch.from_numpy,
            mps=SimpleNamespace(synchronize=Mock()))

    def test_full_question_and_body_passages_have_ragged_fp16_vectors(self):
        """All later clues survive; model prefixes are added once by task routing."""
        question = " ".join(f"clue{i}" for i in range(100))
        query = self.encoder.encode_query(question)
        documents = self.encoder.encode_passages(["original body", "one"])
        self.assertEqual(query.shape, (103, 128))
        self.assertEqual([array.shape for array in documents], [(5, 128), (4, 128)])
        self.assertTrue(all(array.dtype == np.float16 for array in [query, *documents]))
        calls = self.encoder.model.calls
        self.assertEqual(calls[0]["texts"], [question])
        self.assertEqual(calls[1]["texts"], ["original body", "one"])
        self.assertEqual([call["task"] for call in calls], ["query", "document"])
        self.assertEqual(calls[0]["kwargs"], {
            "batch_size": 8, "show_progress_bar": False,
            "convert_to_numpy": True, "normalize_embeddings": False})
        self.assertEqual(self.encoder._torch.mps.synchronize.call_count, 4)

    def test_oversized_inputs_fail_before_any_encoding(self):
        """Reject an over-window input rather than silently discard its final clues."""
        with patch.object(encoder, "MAX_TOKENS", 8), self.assertRaisesRegex(ValueError, "token window"):
            self.encoder.encode_query("one two three four five six")
        self.assertFalse(self.encoder.model.calls)

    def test_preprocessing_truncation_fixed_padding_and_changed_ids_are_rejected(self):
        """Raw token counts alone cannot establish actual model input retention."""
        for attribute, value in (("truncate_at", 4), ("fixed_width", 8192), ("corrupt_ids", True)):
            with self.subTest(attribute=attribute):
                self.encoder.model = FakeModel()
                setattr(self.encoder.model, attribute, value)
                with self.assertRaises(ValueError):
                    self.encoder.encode_query("one two three four five six")
                self.assertFalse(self.encoder.model.calls)

    def test_empty_passages_and_invalid_texts(self):
        """An empty corpus is valid; invalid individual inputs are not encoded."""
        self.assertEqual(self.encoder.encode_passages([]), [])
        for text in ("", " \n ", None, 7):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.encoder.encode_query(text)
        self.assertFalse(self.encoder.model.calls)

    def test_invalid_vector_outputs_are_rejected(self):
        """Detect corrupt dimensions, nonfinite values, zero vectors and precision."""
        valid = np.zeros((2, 128), dtype=np.float16)
        valid[:, 0] = 1
        broken = [valid[:, :64], valid.astype(np.float32), np.zeros_like(valid),
                  np.full_like(valid, np.nan)]
        for array in broken:
            with self.subTest(shape=array.shape, dtype=array.dtype), self.assertRaises(ValueError):
                encoder._checked_vectors([array], [2])
        with self.assertRaises(ValueError):
            encoder._checked_vectors([], [2])

    def test_score_uses_each_query_tokens_best_match_then_sums(self):
        """Fine-grained matching differs from one whole-passage vector similarity."""
        query = np.zeros((2, 128), dtype=np.float16)
        query[0, 0], query[1, 1] = 1, 1
        matching = query.copy()
        partial = query[:1].copy()
        unrelated = np.zeros((1, 128), dtype=np.float16)
        unrelated[0, 2] = 1
        values = self.encoder.score(query, [matching, partial, unrelated])
        np.testing.assert_array_equal(values, [2, 1, 0])
        self.assertEqual(values.dtype, np.float32)
        self.assertEqual(self.encoder.model.last_score_kwargs,
                         {"device": "mps", "chunk_elements": 10_000_000})
        self.assertEqual(self.encoder._torch.mps.synchronize.call_count, 2)
        self.assertEqual(self.encoder.score(query, []).shape, (0,))

    def test_constructor_requires_local_safe_model_loading_and_records_provenance(self):
        """No download/remote code or invented Hugging Face revision enters identity."""
        with tempfile.TemporaryDirectory() as folder:
            model_path = Path(folder)
            (model_path / "config_sentence_transformers.json").write_text(
                json.dumps({"do_query_expansion": False}))
            assets = {"supplier_commit": "supplied", "files_sha256": {"weights": "fingerprint"}}
            factory = Mock(return_value=self.encoder.model)
            with patch.object(encoder, "MODEL_PATH", model_path), \
                    patch.object(encoder, "_verified_assets", return_value=assets), \
                    patch.object(encoder, "version", return_value="test-version"), \
                    patch.object(torch.backends.mps, "is_available", return_value=True), \
                    patch.dict(sys.modules, {"sentence_transformers": SimpleNamespace(MultiVectorEncoder=factory)}):
                loaded = encoder.MLateOnEncoder()
            factory.assert_called_once_with(
                str(model_path), device="mps", local_files_only=True, trust_remote_code=False,
                model_kwargs={"dtype": torch.float16, "attn_implementation": "sdpa"})
            self.assertEqual(loaded.identity["supplier_commit"], "supplied")
            self.assertNotIn("revision", loaded.identity)
            self.assertFalse(loaded.identity["truncation"])
            self.assertIsNone(loaded.identity["query_expansion"])


class AssetVerificationTests(unittest.TestCase):
    """Exercise exact-byte checks using small local files, never actual model weights."""

    def setUp(self):
        """Create the required asset layout and an independently hashed manifest."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)
        names = {"config.json", "config_sentence_transformers.json", "modules.json",
                 "sentence_bert_config.json", "tokenizer.json", "tokenizer_config.json"}
        names.update(encoder.WEIGHT_HASHES)
        names.update(f"{n}_Dense/config.json" for n in (1, 2, 3))
        rows = []
        for name in sorted(names):
            path = self.path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            content = ("tiny asset " + name).encode()
            path.write_bytes(content)
            rows.append({"file": name, "bytes": len(content),
                         "sha256": hashlib.sha256(content).hexdigest()})
        self.manifest = {"repository": encoder.MODEL_NAME, "supplier_commit": encoder.SUPPLIER_COMMIT,
                         "files": rows}
        self.weights = {row["file"]: row["sha256"] for row in rows if row["file"].endswith("safetensors")}
        self._save_manifest()
        path_patch = patch.object(encoder, "MODEL_PATH", self.path)
        weights_patch = patch.object(encoder, "WEIGHT_HASHES", self.weights)
        path_patch.start()
        weights_patch.start()
        self.addCleanup(path_patch.stop)
        self.addCleanup(weights_patch.stop)

    def _save_manifest(self):
        """Publish intentional fixture changes before each validation attempt."""
        (self.path / "asset-manifest.json").write_text(json.dumps(self.manifest))

    def test_asset_hashes_and_supplier_identity_are_returned(self):
        """The index can identify exactly which supplied bytes produced its vectors."""
        assets = encoder._verified_assets()
        self.assertEqual(assets["supplier_commit"], encoder.SUPPLIER_COMMIT)
        self.assertEqual(len(assets["files_sha256"]), len(self.manifest["files"]))

    def test_changed_asset_bytes_are_rejected(self):
        """A stale or damaged download cannot silently reuse an index identity."""
        (self.path / "tokenizer.json").write_text("changed")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            encoder._verified_assets()

    def test_missing_duplicate_and_unsafe_manifest_assets_are_rejected(self):
        """Require completeness and keep all verified paths inside the model folder."""
        original = deepcopy(self.manifest)
        for rows in (original["files"][1:], original["files"] + [original["files"][0]],
                     original["files"] + [{"file": "../escape", "bytes": 0, "sha256": "bad"}]):
            with self.subTest(count=len(rows)):
                self.manifest = {**original, "files": rows}
                self._save_manifest()
                with self.assertRaises(ValueError):
                    encoder._verified_assets()


if __name__ == "__main__":
    unittest.main()

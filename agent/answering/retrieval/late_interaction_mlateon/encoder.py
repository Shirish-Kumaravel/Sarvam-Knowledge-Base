"""Encode and compare full questions/passages with the local mLateOn checkpoint.

The model produces one normalized 128-dimensional vector per retained token.
Passage encoding happens during preparation; each search encodes its question
once and scores stored passage vectors with exact MaxSim. This module owns
model execution only, leaving source records, passage windows and selection to
the retrieval method. Loading never downloads assets or executes remote code.
"""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np


MODEL_NAME = "lightonai/mLateOn"
MODEL_PATH = Path(__file__).resolve().parents[4] / "data/models/mLateOn"
SUPPLIER_COMMIT = "8bb2c979bd3e036d27bcbaff5eb000a81d67ea01"
WEIGHT_HASHES = {
    "model.safetensors": "f72148b87da45a9d94cca3dae9571fbd652c6803d381f67a6460418212af5db9",
    "1_Dense/model.safetensors": "ea7543f3eb4be49cb9061b45e3e5898786f729b8a90dfe59e01e8bde70ccbc2b",
    "2_Dense/model.safetensors": "84d89c6b79918d4c944fe4da88e1cccb7daab85bd7b53d16c9619006a656b5a1",
    "3_Dense/model.safetensors": "d18d32c042cc76f53e3c7dd9fa220a1f380237a066d0c48e6b1139ddcbac8d60",
}
PROMPTS = {"query": "[Q] ", "document": "[D] "}
DIMENSIONS = 128
MAX_TOKENS = 8192
BATCH_SIZE = 8
CHUNK_ELEMENTS = 10_000_000


def _verified_assets() -> dict:
    """Check supplied asset bytes and pin all four learned weight fingerprints."""
    manifest = json.loads((MODEL_PATH / "asset-manifest.json").read_text(encoding="utf-8"))
    if (manifest["repository"] != MODEL_NAME
            or manifest["supplier_commit"] != SUPPLIER_COMMIT):
        raise ValueError("The local mLateOn asset provenance differs from the supplied checkpoint")
    required = {"config.json", "config_sentence_transformers.json", "modules.json",
                "sentence_bert_config.json", "tokenizer.json", "tokenizer_config.json"}
    required.update(WEIGHT_HASHES)
    required.update(f"{number}_Dense/config.json" for number in (1, 2, 3))
    hashes = {}
    for record in manifest["files"]:
        relative = record["file"]
        path = MODEL_PATH / relative
        if relative in hashes or not path.resolve().is_relative_to(MODEL_PATH.resolve()):
            raise ValueError("The mLateOn manifest contains a duplicate or unsafe asset path")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != record["bytes"] or digest != record["sha256"]:
            raise ValueError("A local mLateOn asset differs from its recorded fingerprint")
        hashes[relative] = digest
    if not required <= hashes.keys():
        raise ValueError("The mLateOn manifest omits required model assets")
    if any(hashes[name] != fingerprint for name, fingerprint in WEIGHT_HASHES.items()):
        raise ValueError("The mLateOn learned weights do not match the verified checkpoint")
    return {"supplier_commit": manifest["supplier_commit"], "files_sha256": hashes}


def _checked_vectors(values, expected_lengths: list[int]) -> list[np.ndarray]:
    """Validate ragged token vectors before they are stored or searched."""
    if len(values) != len(expected_lengths):
        raise ValueError("mLateOn returned an unexpected number of embedding sequences")
    checked = []
    for value, tokens in zip(values, expected_lengths):
        array = np.asarray(value)
        if (array.shape != (tokens, DIMENSIONS) or array.dtype != np.float16
                or not np.isfinite(array).all()):
            raise ValueError("mLateOn returned invalid token-vector shape, precision or values")
        # Norms are checked in float32; the stored vectors retain their fp16
        # values. The tolerance covers rounding in the checkpoint's Normalize.
        lengths = np.linalg.norm(array.astype(np.float32), axis=1)
        if not np.allclose(lengths, 1, rtol=0, atol=0.005):
            raise ValueError("mLateOn token vectors must be normalized")
        checked.append(np.ascontiguousarray(array))
    return checked


class MLateOnEncoder:
    """Keep one verified local token encoder resident on the Apple GPU."""

    def __init__(self):
        """Load the working checkpoint configuration without truncation overrides."""
        assets = _verified_assets()
        config = json.loads((MODEL_PATH / "config_sentence_transformers.json").read_text())
        if config.get("do_query_expansion") is not False:
            raise ValueError("The supplied mLateOn checkpoint must disable query expansion")

        # These libraries are expensive to import, so unrelated retrieval
        # methods and offline source-ingestion operations never import them.
        import torch
        from sentence_transformers import MultiVectorEncoder

        if not torch.backends.mps.is_available():
            raise RuntimeError("This mLateOn experiment requires the Mac's MPS GPU backend")
        self._torch = torch
        self.model = MultiVectorEncoder(
            str(MODEL_PATH), device="mps", local_files_only=True,
            trust_remote_code=False,
            model_kwargs={"dtype": torch.float16, "attn_implementation": "sdpa"},
        ).to(device="mps", dtype=torch.float16).eval()
        self._validate_configuration()
        self.identity = {
            "model": MODEL_NAME, **assets, "dimensions": DIMENSIONS,
            "representation": "one-vector-per-token", "vector_dtype": "float16",
            "normalization": "checkpoint-token-l2", "similarity": "exact-maxsim",
            "query_prompt": PROMPTS["query"], "passage_prompt": PROMPTS["document"],
            "max_tokens": MAX_TOKENS, "truncation": False, "query_expansion": None,
            "device": "mps", "weight_dtype": "float16", "attention": "sdpa",
            "batch_size": BATCH_SIZE, "maxsim_chunk_elements": CHUNK_ELEMENTS,
            "libraries": {name: version(name) for name in
                          ("sentence-transformers", "transformers", "torch", "numpy", "tokenizers")},
        }

    def _validate_configuration(self) -> None:
        """Reject loader changes that would silently alter the proven checkpoint."""
        backbone = self.model[0]
        normalizers = [module for module in self.model if type(module).__name__ == "Normalize"]
        masks = [module for module in self.model if type(module).__name__ == "MultiVectorMask"]
        parameters = list(self.model.parameters())
        if (self.model.prompts != PROMPTS or backbone.query_expansion is not None
                or backbone.query_length != MAX_TOKENS or backbone.document_length != MAX_TOKENS
                or backbone.auto_model.config._attn_implementation != "sdpa"
                or self.model.similarity_fn_name != "maxsim"
                or [getattr(module, "module_input_name", None) for module in normalizers] != ["token_embeddings"]
                or [module.skiplist_words for module in masks] != [[]]
                or not parameters
                or any(parameter.dtype != self._torch.float16 for parameter in parameters)
                or any(not str(parameter.device).startswith("mps") for parameter in parameters)):
            raise ValueError("The loaded mLateOn markers, masking, normalization or execution settings differ")

    def _input_lengths(self, texts: list[str], task: str) -> list[int]:
        """Verify actual prompt-aware inputs equal their complete untruncated tokens."""
        prefix = PROMPTS[task]
        expected = self.model.tokenizer(
            [prefix + text for text in texts], truncation=False,
            padding=False, add_special_tokens=True,
        )["input_ids"]
        lengths = [len(tokens) for tokens in expected]
        if any(length > MAX_TOKENS for length in lengths):
            raise ValueError("An mLateOn input exceeds its token window; no text was truncated")
        features = self.model.preprocess(texts, prompt=prefix, task=task)
        ids, mask = features["input_ids"], features["attention_mask"].bool()
        if ids.shape[1] != max(lengths) or "query_expansion_positions" in features:
            raise ValueError("mLateOn preprocessing unexpectedly expanded or fixed the input width")
        for row, tokens in enumerate(expected):
            if ids[row][mask[row]].tolist() != tokens:
                raise ValueError("mLateOn preprocessing changed or truncated the complete input")
        return lengths

    def _encode(self, texts: list[str], task: str) -> list[np.ndarray]:
        """Encode full original text, preserving the trained task markers exactly once."""
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("mLateOn encoding inputs must be nonempty strings")
        lengths = self._input_lengths(texts, task)
        encode = self.model.encode_query if task == "query" else self.model.encode_document
        self._torch.mps.synchronize()
        vectors = encode(
            texts, batch_size=BATCH_SIZE, show_progress_bar=False,
            convert_to_numpy=True, normalize_embeddings=False,
        )
        self._torch.mps.synchronize()
        # The installed loader restores the checkpoint's token Normalize
        # module. We validate its output rather than normalizing twice.
        return _checked_vectors(vectors, lengths)

    def encode_passages(self, texts: list[str]) -> list[np.ndarray]:
        """Encode body passages only; metadata never enters this representation."""
        return self._encode(texts, "document")

    def encode_query(self, question: str) -> np.ndarray:
        """Encode one complete original question without conversational history."""
        return self._encode([question], "query")[0]

    def score(self, query: np.ndarray, passage_vectors: list[np.ndarray]) -> np.ndarray:
        """Score every passage by exact token MaxSim, using bounded MPS chunks."""
        if not passage_vectors:
            return np.empty(0, dtype=np.float32)
        # Stored arrays were validated on index load. Zero-copy CPU tensor
        # views avoid copying the full token matrix on every question; MaxSim
        # transfers chunks to MPS and accumulates scores in float32.
        torch = self._torch
        query = _checked_vectors([query], [len(query)])[0]
        documents = [torch.from_numpy(vector) for vector in passage_vectors]
        torch.mps.synchronize()
        scores = self.model.similarity(
            [torch.from_numpy(query)], documents,
            device="mps", chunk_elements=CHUNK_ELEMENTS,
        )
        torch.mps.synchronize()
        values = scores.detach().cpu().numpy().astype(np.float32, copy=False)
        if values.shape != (1, len(documents)) or not np.isfinite(values).all():
            raise ValueError("mLateOn MaxSim returned invalid passage scores")
        return values[0]

"""Encode passages and questions locally with the pinned Qwen embedding model.

This file owns model loading and numerical embeddings only. Source storage,
chunking, ranking and benchmark scoring live elsewhere. The local model files
are required: loading never downloads weights or executes remote model code.
"""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np


MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
MODEL_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
MODEL_PATH = Path(__file__).resolve().parents[4] / "data/models/Qwen3-Embedding-0.6B"
WEIGHTS_SHA256 = "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd"
QUERY_PROMPT = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
BATCH_SIZE = 16
MAX_TOKENS = 32768


def _verified_files() -> dict:
    """Verify every saved asset and identify the exact local model snapshot."""
    manifest = json.loads((MODEL_PATH / "asset-manifest.json").read_text(encoding="utf-8"))
    if manifest["repository"] != MODEL_NAME or manifest["revision"] != MODEL_REVISION:
        raise ValueError("The local embedding model is not the expected Qwen release")
    hashes = {}
    for record in manifest["files"]:
        path = MODEL_PATH / record["file"]
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != record["bytes"] or digest != record["sha256"]:
            raise ValueError("A local embedding-model file differs from its manifest")
        hashes[record["file"]] = digest
    if hashes.get("model.safetensors") != WEIGHTS_SHA256:
        raise ValueError("The local Qwen weights do not match the pinned release")
    return hashes


class QwenEncoder:
    """Keep one local embedding model resident across preparation and questions."""

    def __init__(self):
        """Verify local assets and select Apple GPU execution with no silent fallback."""
        assets = _verified_files()
        import torch
        from sentence_transformers import SentenceTransformer

        if not torch.backends.mps.is_available():
            raise RuntimeError("This dense experiment requires the Mac's MPS GPU backend")
        self.model = SentenceTransformer(
            str(MODEL_PATH), device="mps", local_files_only=True,
            trust_remote_code=False,
            model_kwargs={"torch_dtype": torch.float16, "attn_implementation": "sdpa"},
        )
        self.model.max_seq_length = MAX_TOKENS
        # The saved Sentence Transformers modules perform last-token pooling
        # and normalization. Explicit prompt names avoid a missing/double prefix.
        if (self.model.prompts.get("query") != QUERY_PROMPT
                or self.model.prompts.get("document") != ""
                or self.model.get_embedding_dimension() != 1024
                or self.model[1].pooling_mode != "lasttoken"):
            raise ValueError("The local Qwen encoding configuration is unexpected")
        self.identity = {
            "model": MODEL_NAME, "revision": MODEL_REVISION, "files_sha256": assets,
            "dimensions": 1024, "device": "mps", "weight_dtype": "float16",
            "vector_dtype": "float32", "pooling": "last-token", "normalization": "l2",
            "query_prompt": QUERY_PROMPT, "passage_prompt": "",
            "max_tokens": MAX_TOKENS, "truncation": False,
            "batch_size": BATCH_SIZE, "attention": "sdpa",
            "libraries": {name: version(name) for name in
                          ("sentence-transformers", "transformers", "torch", "numpy", "tokenizers")},
        }

    def _encode(self, texts: list[str], prompt_name: str) -> np.ndarray:
        """Reject oversized inputs, then encode full text and normalize in float32."""
        prefix = self.model.prompts[prompt_name]
        # A word count is not a token limit. Check the complete strings before
        # Sentence Transformers could truncate them at its maximum length.
        for text in texts:
            tokens = self.model.tokenizer(prefix + text, truncation=False)["input_ids"]
            if len(tokens) > MAX_TOKENS:
                raise ValueError("An embedding input exceeds Qwen's token window; no text was truncated")
        vectors = self.model.encode(
            texts, prompt_name=prompt_name, batch_size=BATCH_SIZE,
            show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=False,
        ).astype(np.float32)
        lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(vectors).all() or not np.isfinite(lengths).all() or (lengths <= 0).any():
            raise ValueError("Qwen returned nonfinite or zero embeddings")
        return vectors / lengths

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        """Encode the selected method's passage text without adding query instructions."""
        return self._encode(texts, "document")

    def encode_query(self, question: str) -> np.ndarray:
        """Encode one question with the official retrieval instruction exactly once."""
        return self._encode([question], "query")[0]

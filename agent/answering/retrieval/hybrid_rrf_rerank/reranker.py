"""Load the local Qwen reranker and score complete question/passage pairs.

This module owns numerical relevance scoring only. It does not search, create
embeddings, read source databases, select passages or call the answering API.
"""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np


MODEL_NAME = "Qwen/Qwen3-Reranker-0.6B"
MODEL_REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
MODEL_PATH = Path(__file__).resolve().parents[4] / "data/models/Qwen3-Reranker-0.6B"
WEIGHTS_SHA256 = "27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b"
DEFAULT_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
BATCH_SIZE = 8
MAX_TOKENS = 32768
REQUIRED_FILES = (
    "config.json", "config_sentence_transformers.json", "generation_config.json",
    "modules.json", "sentence_bert_config.json", "chat_template.jinja",
    "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json",
    "1_LogitScore/config.json", "model.safetensors",
)


def _verified_files() -> dict:
    """Identify every required local asset and verify the pinned learned weights."""
    hashes = {}
    for relative in REQUIRED_FILES:
        with (MODEL_PATH / relative).open("rb") as stream:
            hashes[relative] = hashlib.file_digest(stream, "sha256").hexdigest()
    if hashes["model.safetensors"] != WEIGHTS_SHA256:
        raise ValueError("The local reranker weights differ from the downloaded release")
    head = json.loads((MODEL_PATH / "1_LogitScore/config.json").read_text())
    if head != {"true_token_id": 9693, "false_token_id": 2152}:
        raise ValueError("The local reranker has unexpected relevance-scoring tokens")
    return hashes


class QwenReranker:
    """Keep one verified local relevance model resident on the Mac GPU."""

    def __init__(self):
        """Load only local assets, with no model download, remote code or CPU fallback."""
        assets = _verified_files()
        import torch
        from sentence_transformers import CrossEncoder

        if not torch.backends.mps.is_available():
            raise RuntimeError("The local reranker requires the Mac's MPS GPU backend")
        self.model = CrossEncoder(
            str(MODEL_PATH), device="mps", local_files_only=True, trust_remote_code=False,
            model_kwargs={"dtype": torch.float16, "attn_implementation": "sdpa"},
        )
        self.model.max_seq_length = MAX_TOKENS
        if (self.model.prompts.get("query") != DEFAULT_INSTRUCTION
                or self.model.tokenizer.convert_tokens_to_ids("yes") != 9693
                or self.model.tokenizer.convert_tokens_to_ids("no") != 2152
                or not isinstance(self.model.activation_fn, torch.nn.Identity)):
            raise ValueError("The local reranker has an unexpected prompt or scoring configuration")
        self.identity = {
            "model": MODEL_NAME, "requested_revision": MODEL_REVISION,
            "files_sha256": assets, "device": "mps", "weight_dtype": "float16",
            "score_dtype": "float32", "score_kind": "yes-minus-no-logit-margin",
            "default_instruction": DEFAULT_INSTRUCTION, "batch_size": BATCH_SIZE,
            "max_tokens": MAX_TOKENS, "truncation": False,
            "attention": "sdpa", "logits_to_keep": 1, "use_cache": False,
            "libraries": {name: version(name) for name in
                          ("sentence-transformers", "transformers", "torch", "numpy", "tokenizers")},
        }

    def _pair_length(self, question: str, passage: str, instruction: str) -> int:
        """Count the full official chat template, without padding or truncation.

        Transformers 5 defaults to a dictionary here. Explicitly request a token
        list so a dictionary's key count cannot masquerade as the input length.
        """
        messages = [{"role": "system", "content": instruction},
                    {"role": "query", "content": question},
                    {"role": "document", "content": passage}]
        tokens = self.model.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False,
            padding=False, truncation=False, return_tensors=None, return_dict=False,
        )
        if not isinstance(tokens, list) or any(type(token) is not int for token in tokens):
            raise ValueError("Unexpected reranker tokenization output")
        return len(tokens)

    def score(self, question: str, texts: list[str], *,
              instruction: str = DEFAULT_INSTRUCTION) -> np.ndarray:
        """Return one finite relevance margin per full passage, in the input order."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("The reranker question must be a non-empty string")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("The reranker instruction must be a non-empty string")
        if not isinstance(texts, list) or any(not isinstance(text, str) for text in texts):
            raise ValueError("Reranker passages must be a list of strings")
        if not texts:
            return np.empty(0, dtype=np.float32)
        for text in texts:
            if self._pair_length(question, text, instruction) > MAX_TOKENS:
                raise ValueError("A reranker input exceeds its token window; no text was truncated")

        # The bundled LogitScore head compares only final-token yes/no logits.
        # Last-token-only computation avoids allocating sequence-wide vocabulary
        # scores. Margins are not probabilities: use ordering, never a 0.5 cutoff.
        scores = self.model.predict(
            [(question, text) for text in texts], prompt=instruction,
            batch_size=BATCH_SIZE, show_progress_bar=False,
            processing_kwargs={"text": {"truncation": False, "logits_to_keep": 1}},
            use_cache=False,
        )
        scores = np.asarray(scores, dtype=np.float32)
        if scores.shape != (len(texts),) or not np.isfinite(scores).all():
            raise ValueError("The reranker returned invalid relevance scores")
        return scores

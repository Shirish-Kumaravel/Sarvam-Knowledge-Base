"""Retain the per-question-token matches normally reduced to one MaxSim score.

The installed scorer already pads variable-length passages, excludes padding
from maxima, and limits temporary tensor size. Reuse that chunking with a small
reducer that retains the query-token dimension instead of summing it away.
This module loads no model and never changes the original encoder or vectors.
"""

import numpy as np


def _token_maxima(queries, documents, query_mask, document_mask):
    """Compute the scorer's original dot-product maxima without the final sum."""
    import torch

    similarities = torch.einsum("ash,bth->abst", queries, documents)
    if document_mask is not None:
        similarities.masked_fill_(
            ~document_mask.bool().unsqueeze(0).unsqueeze(2),
            torch.finfo(similarities.dtype).min)
    maxima = similarities.max(dim=-1).values.float()
    if query_mask is not None:
        maxima = maxima * query_mask.unsqueeze(1)
    return maxima


def token_profiles(query: np.ndarray, passage_vectors: list[np.ndarray], encoder,
                   *, chunk_elements: int | None = None) -> np.ndarray:
    """Return passage-by-question-token best similarities using saved embeddings.

    The result is N passages by Q retained question tokens, before clamping or
    collective selection. Input arrays keep the existing float16 representation;
    maxima come back as float32. No query words or trained marker tokens are
    removed. The installed library version is part of the verified encoder
    identity; CPU tests check that summing these profiles reproduces its scorer.
    """
    import torch
    from sentence_transformers.util.similarity import _maxsim

    query = np.asarray(query)
    if (query.ndim != 2 or query.shape[0] == 0
            or query.shape[1] != encoder.identity["dimensions"]
            or query.dtype != np.float16 or not np.isfinite(query).all()):
        raise ValueError("The question needs finite float16 token vectors of the encoder width")
    if not passage_vectors:
        return np.empty((0, len(query)), dtype=np.float32)
    for values in passage_vectors:
        if (values.ndim != 2 or values.shape[0] == 0
                or values.shape[1] != query.shape[1]
                or values.dtype != np.float16 or not np.isfinite(values).all()):
            raise ValueError("Passages need finite nonempty float16 token-vector matrices")
    budget = (encoder.identity.get("maxsim_chunk_elements", 10_000_000)
              if chunk_elements is None else chunk_elements)
    if type(budget) is not int or budget < 1:
        raise ValueError("The similarity chunk allowance must be a positive integer")
    device = torch.device(encoder.identity.get("device", "cpu"))
    if device.type == "mps":
        torch.mps.synchronize()
    # _maxsim's ordinary reducer returns query-by-passage scores. This reducer
    # retains an extra token dimension; its existing chunk concatenation keeps
    # passage order and gives one query-by-passage-by-token result.
    with torch.inference_mode():
        values = _maxsim(
            [torch.from_numpy(query)],
            [torch.from_numpy(vector) for vector in passage_vectors],
            device=device, chunk_elements=budget, length_normalize=False,
            score_chunk=_token_maxima)
    if device.type == "mps":
        torch.mps.synchronize()
    profiles = values.detach().cpu().numpy().astype(np.float32, copy=False)
    if (profiles.shape != (1, len(passage_vectors), len(query))
            or not np.isfinite(profiles).all()):
        raise ValueError("The token scorer returned an invalid passage-by-question profile")
    return profiles[0]

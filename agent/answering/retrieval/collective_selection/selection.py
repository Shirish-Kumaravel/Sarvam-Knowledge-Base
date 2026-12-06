"""Choose passages by their combined coverage of the original question tokens.

Each input row identifies one unchanged source passage. Its profile contains one
best passage-token similarity per question token, already computed by mLateOn.
We greedily choose the passage adding the most coverage beyond those selected.
This module uses no model, source text, query parsing or pairwise diversity rule.
It keeps the incoming rank order for exact ties and fills the existing passage
allowance even when remaining gains are zero. Overlapping windows remain allowed.
"""

from collections import Counter

import numpy as np


def _positive_limit(value: int, name: str) -> None:
    """Require positive integer selection bounds, excluding booleans."""
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _checked_rows(rows: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    """Validate unique original passage identities without sorting their ranks."""
    checked, seen = [], set()
    for row in rows:
        if (not isinstance(row, (tuple, list)) or len(row) != 3
                or not isinstance(row[0], str) or not row[0]
                or type(row[1]) is not int or type(row[2]) is not int
                or not 0 <= row[1] < row[2]):
            raise ValueError("Each passage needs a document ID and nonempty integer source range")
        identity = tuple(row)
        if identity in seen:
            raise ValueError("Collective-selection rows must not contain duplicate passages")
        seen.add(identity)
        checked.append(identity)
    return checked


def select_collectively(rows: list[tuple[str, int, int]], profiles: np.ndarray, *,
                        top_k: int = 16,
                        max_passages_per_article: int = 6) -> tuple[list[tuple], list[dict]]:
    """Greedily maximize additional query-token coverage under the article cap.

    For selected passages S, coverage is sum_q max(0, max_{p in S} profile[p,q]).
    Every question-token column participates equally, including any model
    markers retained upstream. Negative similarities contribute zero, matching
    an initially uncovered question; positive values are not reweighted.

    Input profiles are copied to nonnegative float32 values, with float64 sums
    for stable accumulation. Exact gain ties retain incoming candidate order.
    Zero gain does not stop selection: the method fills up to top_k passages
    whenever the per-article cap permits, preserving the baseline allowance.
    Returned diagnostics describe this matching objective, not verified facts.
    """
    _positive_limit(top_k, "top_k")
    _positive_limit(max_passages_per_article, "max_passages_per_article")
    candidates = _checked_rows(rows)
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.asarray(profiles, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ValueError("Profiles must be a finite numeric passage-by-question-token matrix") from error
    if values.ndim != 2 or values.shape[0] != len(candidates):
        raise ValueError("Profiles must have one row per candidate passage and one column per question token")
    if len(candidates) and values.shape[1] == 0:
        raise ValueError("Nonempty candidates require at least one question-token column")
    if not np.isfinite(values).all():
        raise ValueError("Profiles must contain only finite float32 values")
    if not candidates:
        return [], []

    # Clamping creates a separate array; neither input profiles nor source rows
    # are mutated. No question-token columns are dropped or assigned weights.
    positive = np.maximum(values, np.float32(0.0))
    covered = np.zeros(positive.shape[1], dtype=np.float32)
    selected, trace, used = [], [], set()
    article_counts = Counter()

    while len(selected) < top_k:
        eligible = [index for index, row in enumerate(candidates)
                    if index not in used
                    and article_counts[row[0]] < max_passages_per_article]
        if not eligible:
            break

        # Repeated evidence for an already-covered token earns only the increase
        # in its best similarity, rather than another full independent score.
        gains = np.sum(np.maximum(positive[eligible], covered) - covered,
                       axis=1, dtype=np.float64)
        local_best = int(np.argmax(gains))
        index = eligible[local_best]
        row = candidates[index]
        covered = np.maximum(covered, positive[index])
        selected.append(row)
        used.add(index)
        article_counts[row[0]] += 1
        trace.append({
            "rank": len(selected),
            "document_id": row[0],
            "start_char": row[1],
            "end_char": row[2],
            "marginal_gain": float(gains[local_best]),
            "coverage_total": float(np.sum(covered, dtype=np.float64)),
        })
    return selected, trace

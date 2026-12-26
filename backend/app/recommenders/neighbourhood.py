"""Shared pieces of neighbourhood collaborative filtering (course, chapter 4).

A *row* is one learner's ratings, ``{course_id: rating}`` on a 1 to 5 scale.
Rows carry no identity.

    support            n = number of common ratings
    shrinkage          s̃ = n / (n + λ) · s
    admissible         n >= n_min and s̃ > 0
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import sqrt

Row = Mapping[str, float]


def mean(row: Row) -> float:
    return sum(row.values()) / len(row)


def cosine(x: Sequence[float], y: Sequence[float]) -> float:
    """Cosine of two equal-length vectors; 0 when undefined."""
    norm = sqrt(sum(a * a for a in x)) * sqrt(sum(b * b for b in y))
    return sum(a * b for a, b in zip(x, y, strict=True)) / norm if norm > 1e-12 else 0.0


def user_similarity(u: Row, v: Row, measure: str) -> tuple[float, int]:
    """Similarity of two learners on their common courses, and the support.

    ``pearson`` centres each vector on its mean over the common courses;
    it is undefined (0) when one of them is constant.
    """
    common = sorted(u.keys() & v.keys())
    if not common:
        return 0.0, 0
    x = [u[i] for i in common]
    y = [v[i] for i in common]
    if measure == "pearson":
        x_mean, y_mean = sum(x) / len(x), sum(y) / len(y)
        x = [a - x_mean for a in x]
        y = [b - y_mean for b in y]
    return cosine(x, y), len(common)


def item_similarity(i: str, j: str, rows: Sequence[Row], measure: str) -> tuple[float, int]:
    """Similarity of two courses over the learners who rated both.

    ``adjusted_cosine`` first removes each learner's own mean, so that a
    severe and a generous learner count alike.
    """
    x: list[float] = []
    y: list[float] = []
    for row in rows:
        if i in row and j in row:
            offset = mean(row) if measure == "adjusted_cosine" else 0.0
            x.append(row[i] - offset)
            y.append(row[j] - offset)
    return cosine(x, y), len(x)


def shrink(similarity: float, support: int, shrinkage: float) -> float:
    """Trust a similarity less when few ratings support it."""
    return similarity * support / (support + shrinkage) if support else 0.0

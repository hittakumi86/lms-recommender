"""Combining the scores of several engines (course, chapter 7).

    min-max      s̃ = (s − min) / (max − min)     over the candidates that have a score
    weighted     S = Σ a_m·w_m·s̃_m / Σ a_m·w_m  (a_m = 0 when source m has no score)
    adaptive     g(n) = n / (n + τ) ; w_CF = 0.9·g ; w_content = 0.9·(1 − g) ; w_pop = 0.1
    RRF          Σ 1 / (k + rank), over the lists that contain the course

A source's scores are ``{course index: value}``; a course absent from it has
*no* score, which is not the same as a score of zero.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

Scores = Mapping[int, float]


def min_max(scores: Scores) -> dict[int, float]:
    """Rescale to [0, 1]. A constant source cannot rank anything: it is dropped."""
    if not scores:
        return {}
    low, high = min(scores.values()), max(scores.values())
    if high - low <= 1e-12:
        return {}
    return {index: (value - low) / (high - low) for index, value in scores.items()}


def combine(index: int, sources: Mapping[str, Scores], weights: Mapping[str, float]) -> float:
    """Weighted mean over the sources that have a score for this course."""
    present = [name for name, scores in sources.items() if index in scores]
    total = sum(weights[name] for name in present)
    if total <= 0:
        return 0.0
    return sum(weights[name] * sources[name][index] for name in present) / total


def adaptive_weights(history_size: int, tau: float, popularity: float) -> dict[str, float]:
    """The longer the history, the more the collaborative engine is trusted."""
    g = history_size / (history_size + tau) if history_size else 0.0
    share = 1.0 - popularity
    return {"content": share * (1.0 - g), "collaborative": share * g, "popularity": popularity}


def reciprocal_rank_fusion(lists: Sequence[Sequence[int]], k: float) -> dict[int, float]:
    """Fuse ranked lists by rank only, so that score scales do not matter."""
    fused: dict[int, float] = {}
    for ranked in lists:
        for rank, index in enumerate(ranked, start=1):
            fused[index] = fused.get(index, 0.0) + 1.0 / (k + rank)
    return fused

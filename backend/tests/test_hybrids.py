"""Hybrid recommenders, checked on the figures of the course (chapter 7)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from app.recommenders.base import Context, HistoryEntry, Item, Profile
from app.recommenders.fusion import adaptive_weights, combine, min_max, reciprocal_rank_fusion
from app.recommenders.registry import REGISTRY
from app.recommenders.service import recommend

A, B, C, D = 0, 1, 2, 3
WEIGHTS = {"content": 0.5, "collaborative": 0.4, "popularity": 0.1}
HYBRIDS = tuple(name for name, spec in REGISTRY.items() if spec.family == "hybrid")


def test_weighted_table() -> None:
    sources = {
        "content": {A: 0.9, B: 0.4, C: 0.7},
        "collaborative": {A: 0.2, B: 0.9, C: 0.5},
        "popularity": {A: 0.8, B: 0.6, C: 0.2},
    }
    scores = [combine(i, sources, WEIGHTS) for i in (A, B, C)]
    assert scores == pytest.approx([0.61, 0.62, 0.57])


def test_new_course_is_not_penalised_for_its_missing_collaborative_score() -> None:
    sources: dict[str, dict[int, float]] = {
        "content": {D: 0.8},
        "collaborative": {},
        "popularity": {D: 0.0},
    }
    assert combine(D, sources, WEIGHTS) == pytest.approx(2 / 3)


def test_min_max_before_weighting() -> None:
    sources = {
        "content": min_max({A: 0.9, B: 0.4, C: 0.7}),
        "collaborative": min_max({A: 2.0, B: 8.0, C: 5.0}),
    }
    weights = {"content": 0.6, "collaborative": 0.4}
    scores = [combine(i, sources, weights) for i in (A, B, C)]
    assert scores == pytest.approx([0.60, 0.40, 0.56])
    assert min_max({A: 3.0, B: 3.0}) == {}  # a constant source is switched off


@pytest.mark.parametrize(("n", "g"), [(0, 0.0), (5, 0.5), (20, 0.8)])
def test_adaptive_weights(n: int, g: float) -> None:
    weights = adaptive_weights(n, 5, 0.1)
    assert weights["collaborative"] == pytest.approx(0.9 * g)
    assert weights["content"] == pytest.approx(0.9 * (1 - g))


def test_reciprocal_rank_fusion() -> None:
    fused = reciprocal_rank_fusion([[A, C, B], [B, C, D]], k=1)
    assert [fused[i] for i in (A, B, C, D)] == pytest.approx([0.5, 0.75, 2 / 3, 0.25])
    assert sorted(fused, key=lambda i: -fused[i]) == [B, C, A, D]


def context(history: tuple[str, ...] = (), interests: tuple[str, ...] = ()) -> Context:
    texts = {"a": "python boucles", "b": "python pandas", "c": "réseaux tcp", "d": "python avancé"}
    items = tuple(
        Item(id=key, title=key, document=text, learners=n)
        for n, (key, text) in enumerate(texts.items())
    )
    community = ({"a": 4.0, "b": 3.0}, {"a": 3.0, "c": 4.0}, {"a": 3.0, "b": 4.0})
    profile = Profile(
        interests=interests,
        history=tuple(HistoryEntry(key, 1.0) for key in history),
        exclude=frozenset(history),
        ratings=tuple((key, 3.0) for key in history),
    )
    return Context(items, profile, datetime(2026, 12, 26, tzinfo=UTC), community=community)


@pytest.mark.parametrize("algorithm", HYBRIDS)
def test_hybrids_recommend_only_new_courses(algorithm: str) -> None:
    ctx = context(history=("a",))
    result = recommend(algorithm, ctx, limit=3, fill=False)
    assert result.effective_algorithm == algorithm
    chosen = [ctx.items[entry.index].id for entry in result.entries]
    assert chosen and "a" not in chosen
    assert len(chosen) == len(set(chosen))
    assert all(entry.reason for entry in result.entries)


@pytest.mark.parametrize("algorithm", HYBRIDS)
def test_hybrids_without_any_signal_fall_back(algorithm: str) -> None:
    result = recommend(algorithm, context(), limit=3)
    assert result.effective_algorithm == "popular"
    assert result.fallback


def test_declared_interests_are_enough_for_the_weighted_hybrid() -> None:
    ctx = context(interests=("réseaux",))
    result = recommend("hybrid_weighted", ctx, limit=1, fill=False)
    assert ctx.items[result.entries[0].index].id == "c"


def test_switching_changes_engine_at_the_threshold() -> None:
    short = recommend("hybrid_switching", context(history=("a",)), limit=3)
    long = recommend(
        "hybrid_switching", context(history=("a",)), limit=3, parameters={"threshold": 1}
    )
    assert short.metadata["mode"] == "content"
    assert long.metadata["mode"] == "cf"

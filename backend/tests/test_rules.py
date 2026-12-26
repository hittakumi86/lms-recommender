"""Pedagogical rules on a tiny catalogue."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from app.recommenders.base import Context, HistoryEntry, Item, Profile
from app.recommenders.service import recommend

ITEMS = (
    Item(id="a", title="Python 1", document="", topic="Python", level="beginner"),
    Item(id="b", title="Python 2", document="", topic="Python", level="intermediate"),
    Item(id="c", title="Python 3", document="", topic="Python", level="advanced"),
    Item(id="d", title="Réseaux 1", document="", topic="Réseaux", level="beginner", learners=9),
    Item(id="e", title="Réseaux 2", document="", topic="Réseaux", level="intermediate"),
)


def run(
    algorithm: str,
    history: tuple[HistoryEntry, ...] = (),
    interests: tuple[str, ...] = (),
    **parameters: Any,
) -> list[str]:
    profile = Profile(
        interests=interests, history=history, exclude=frozenset(e.item_id for e in history)
    )
    context = Context(ITEMS, profile, datetime(2026, 12, 26, tzinfo=UTC))
    result = recommend(algorithm, context, limit=5, parameters=parameters, fill=False)
    return [ITEMS[entry.index].id for entry in result.entries]


def test_a_new_learner_only_gets_first_level_courses() -> None:
    assert run("level_rules") == ["d", "a"]  # most followed first
    assert run("level_rules", interests=("python",)) == ["a", "d"]


def test_finishing_a_course_opens_the_next_level_only() -> None:
    done = (HistoryEntry("a", 2.0, "avez terminé", True),)
    chosen = run("level_rules", done)
    assert chosen[0] == "b"
    assert "c" not in chosen and "e" not in chosen


def test_following_without_finishing_opens_nothing() -> None:
    assert "b" not in run("level_rules", (HistoryEntry("a", 1.0),))


def test_a_declared_level_opens_the_courses_up_to_it() -> None:
    assert set(run("level_rules", learner_level="intermediate")) == {"a", "b", "d", "e"}


def test_progression_proposes_the_next_step() -> None:
    assert run("progression", (HistoryEntry("a", 2.0, "avez terminé", True),)) == ["b"]


def test_progression_without_history_falls_back() -> None:
    context = Context(ITEMS, Profile(), datetime(2026, 12, 26, tzinfo=UTC))
    assert recommend("progression", context).effective_algorithm == "popular"

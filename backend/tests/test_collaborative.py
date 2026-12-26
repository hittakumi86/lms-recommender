"""Neighbourhood collaborative filtering, checked on the figures of the course (chapter 4)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app import demo_activity
from app.cli import seed_demo
from app.recommenders.base import Context, Item, Profile
from app.recommenders.neighbourhood import item_similarity, shrink, user_similarity
from app.recommenders.ratings import implicit_rating
from app.recommenders.service import recommend
from app.services.recommendations import load_community

FILMS = ("casablanca", "harry", "inception", "interstellar", "lion", "parasite", "pulp", "amelie")
USERS: dict[str, dict[str, float]] = {
    "yasmine": {"inception": 5, "interstellar": 4, "lion": 3},
    "omar": {"inception": 4, "casablanca": 3, "parasite": 5, "pulp": 4},
    "salma": {"casablanca": 5, "parasite": 4, "lion": 5, "harry": 3, "amelie": 5},
    "karim": {"inception": 5, "interstellar": 5, "pulp": 5},
    "nadia": {"casablanca": 4, "interstellar": 3, "parasite": 5, "lion": 4, "amelie": 4},
    "youssef": {"inception": 2, "parasite": 1, "pulp": 3, "harry": 5},
}


def context(
    mine: Mapping[str, float], others: list[dict[str, float]], names: tuple[str, ...]
) -> Context:
    items = tuple(Item(id=name, title=name, document=name) for name in sorted(names))
    profile = Profile(ratings=tuple(sorted(mine.items())), exclude=frozenset(mine))
    return Context(items, profile, datetime(2026, 12, 26, tzinfo=UTC), community=tuple(others))


def scores(algorithm: str, ctx: Context) -> dict[str, float]:
    result = recommend(algorithm, ctx, limit=10, fill=False)
    return {ctx.items[entry.index].id: entry.score for entry in result.entries}


def test_pearson_of_salma_and_nadia_is_minus_one() -> None:
    similarity, support = user_similarity(USERS["salma"], USERS["nadia"], "pearson")
    assert similarity == pytest.approx(-1.0)
    assert support == 4


def test_adjusted_cosine_of_inception_and_parasite() -> None:
    rows = list(USERS.values())
    similarity, support = item_similarity("inception", "parasite", rows, "adjusted_cosine")
    assert support == 2
    assert similarity == pytest.approx(0.868243, abs=1e-6)
    assert shrink(similarity, support, 2) == pytest.approx(0.434122, abs=1e-6)


def test_item_knn_predicts_5_for_yasmine_and_parasite() -> None:
    others = [row for name, row in USERS.items() if name != "yasmine"]
    ctx = context(USERS["yasmine"], others, FILMS)
    assert scores("item_knn", ctx)["parasite"] == pytest.approx(5.0)


def test_user_knn_has_no_neighbour_for_yasmine_and_parasite() -> None:
    others = [row for name, row in USERS.items() if name != "yasmine"]
    ctx = context(USERS["yasmine"], others, FILMS)
    result = recommend("user_knn", ctx, limit=10, fill=False)
    # Nobody is admissible (support of 1, or a negative Pearson): popularity takes over.
    assert result.effective_algorithm == "popular"


def test_user_knn_stream_example_predicts_3_375() -> None:
    mine = {"A": 5.0, "B": 3.0, "C": 1.0}
    others = [{"A": 4.0, "B": 3.0, "C": 2.0, "D": 5.0}, {"A": 5.0, "B": 3.0, "C": 1.0, "D": 2.0}]
    ctx = context(mine, others, ("A", "B", "C", "D"))
    result = recommend("user_knn", ctx, limit=1, parameters={"k": 2}, fill=False)
    assert result.entries[0].score == pytest.approx(3.375)


def test_co_enrolment_jaccard() -> None:
    others = [{"a": 3.0, "b": 3.0}, {"a": 3.0, "b": 3.0}, {"b": 3.0, "c": 3.0}]
    ctx = context({"a": 3.0}, others, ("a", "b", "c"))
    # |a ∩ b| = 2, |a ∪ b| = 3, shrunk by 2 / (2 + 2).
    assert scores("co_enrolment", ctx) == {"b": pytest.approx(1 / 3)}


@pytest.mark.parametrize("algorithm", ["user_knn", "item_knn", "co_enrolment"])
def test_learner_without_history_falls_back(algorithm: str) -> None:
    result = recommend(algorithm, context({}, list(USERS.values()), FILMS), limit=3)
    assert result.effective_algorithm == "popular"
    assert result.fallback


def test_implicit_rating() -> None:
    assert implicit_rating({"enrolled"}) == 3
    assert implicit_rating({"completed", "favorite"}, useful=2) == 5
    assert implicit_rating({"enrolled"}, not_useful=1) == 2


@pytest.mark.anyio
async def test_fictitious_learners_are_created_once_and_removed(db_session: AsyncSession) -> None:
    await seed_demo(db_session)
    assert "created: 40" in await demo_activity.create(db_session)
    assert "created: 0" in await demo_activity.create(db_session)
    community = await load_community(db_session, None)
    assert len(community) == 40
    assert all(1 <= rating <= 5 for row in community for rating in row.values())
    assert "removed: 40" in await demo_activity.remove(db_session)
    assert await load_community(db_session, None) == ()

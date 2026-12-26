"""Fictitious learners, so that collaborative filtering has something to compare.

A new platform has almost no activity. This creates learners whose choices
have a structure (each one prefers two topics), on the published catalogue::

    uv run python -m app.cli demo-activity            # create (idempotent)
    uv run python -m app.cli demo-activity --remove   # delete them all

They are recognisable by their address and nobody knows their password.
Their choices are invented: nothing measured on them says anything about
real learners.
"""

from __future__ import annotations

import random
import secrets
from datetime import timedelta

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.time import utcnow
from app.models.activity import CourseFavorite
from app.models.course import Course, CourseStatus, Enrollment
from app.models.user import User
from app.services import users

LEARNERS = 40
SEED = 42


def address(number: int) -> str:
    return f"apprenant{number:02d}.demo@example.com"


async def create(db: AsyncSession) -> str:
    courses = list(
        await db.scalars(
            select(Course)
            .where(Course.status == CourseStatus.PUBLISHED)
            .order_by(Course.topic, Course.title)
        )
    )
    if len(courses) < 6:
        return "Publish at least 6 courses first (make seed)."
    topics = sorted({course.topic for course in courses})
    rng = random.Random(SEED)  # noqa: S311 (reproducible demo data, not a secret)
    now = utcnow()
    created = 0
    for number in range(1, LEARNERS + 1):
        if await users.get_by_email(db, address(number)) is not None:
            continue
        learner = await users.create_user(
            db,
            email=address(number),
            password=secrets.token_urlsafe(24) + "9a",
            display_name=f"Apprenant démo {number:02d}",
        )
        tastes = rng.sample(topics, min(2, len(topics)))
        liked = [course for course in courses if course.topic in tastes]
        others = [course for course in courses if course.topic not in tastes]
        chosen = rng.sample(liked, min(rng.randint(3, 6), len(liked)))
        chosen += rng.sample(others, min(rng.randint(1, 3), len(others)))
        for course in chosen:
            keen = course.topic in tastes
            joined = now - timedelta(days=rng.randint(1, 200))
            completed = (
                joined + timedelta(days=1) if rng.random() < (0.6 if keen else 0.15) else None
            )
            db.add(
                Enrollment(
                    user_id=learner.id,
                    course_id=course.id,
                    enrolled_at=joined,
                    completed_at=completed,
                )
            )
            if rng.random() < (0.35 if keen else 0.05):
                db.add(CourseFavorite(user_id=learner.id, course_id=course.id))
        await db.commit()
        created += 1
    return f"Fictitious learners created: {created} (already there: {LEARNERS - created})."


async def remove(db: AsyncSession) -> str:
    emails = [address(number) for number in range(1, LEARNERS + 1)]
    ids = list(await db.scalars(select(User.id).where(User.email.in_(emails))))
    await db.execute(delete(User).where(User.id.in_(ids)))  # enrolments cascade
    await db.commit()
    return f"Fictitious learners removed: {len(ids)}."

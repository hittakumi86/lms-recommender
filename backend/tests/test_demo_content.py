"""The demonstration videos and PDF sheets reach storage and are published."""

from __future__ import annotations

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app import demo_media
from app.core.config import Settings
from app.core.storage import S3Storage
from app.models.course import Course, CourseStatus, Lesson, LessonKind
from app.models.media import MediaAsset
from app.models.user import UserRole
from app.services import users


@pytest.mark.anyio
async def test_demo_courses_are_complete_and_not_duplicated(
    db_session: AsyncSession, storage: S3Storage, settings: Settings
) -> None:
    instructor = await users.create_user(
        db_session,
        email="formatrice@example.com",
        password="a-long-password-1",
        display_name="Claire",
        role=UserRole.INSTRUCTOR,
    )

    first = await demo_media.create(db_session, storage, settings, instructor)
    again = await demo_media.create(db_session, storage, settings, instructor)

    expected = demo_media.catalogue()
    videos = sum(len(course["lecons"]) for course in expected)
    published = await db_session.scalar(
        select(func.count()).select_from(Course).where(Course.status == CourseStatus.PUBLISHED)
    )
    kinds = dict(
        (await db_session.execute(select(Lesson.kind, func.count()).group_by(Lesson.kind))).all()
    )
    assert published == len(expected) == len(first)
    assert kinds == {LessonKind.VIDEO: videos, LessonKind.DOCUMENT: len(expected)}
    assert await db_session.scalar(select(func.count()).select_from(MediaAsset)) == videos + len(
        expected
    )
    assert all(line.endswith(": 0 file(s) added") for line in again)

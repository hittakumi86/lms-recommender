"""Demonstration courses with videos and PDF sheets, stored in MinIO.

The files live in ``demo/`` at the root of the repository. Courses are built and
files uploaded through the same services as the Studio (signed upload, content
check, publication rules). Idempotent: only what is missing is added.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.storage import S3Storage
from app.models.course import Course, CourseStatus, LessonKind
from app.models.user import User
from app.schemas.course import CourseCreate, LessonCreate, ModuleCreate
from app.schemas.media import UploadRequest
from app.services import media, studio

DATA = Path(__file__).resolve().parents[2] / "demo"
PDF_TITLE = "Fiche de révision"
CONTENT_TYPES = {".mp4": "video/mp4", ".pdf": "application/pdf"}


def catalogue() -> list[dict[str, Any]]:
    courses: list[dict[str, Any]] = json.loads((DATA / "courses.json").read_text(encoding="utf-8"))
    return courses


def _lessons(entry: dict[str, Any]) -> list[tuple[str, LessonKind, str, Path]]:
    """(title, kind, text, file) of each lesson of a course, in order."""
    videos = [
        (
            lesson["titre"],
            LessonKind.VIDEO,
            "\n".join(f"- {point}" for point in lesson["points"]),
            DATA / "videos" / lesson["video"],
        )
        for lesson in entry["lecons"]
    ]
    sheet = (PDF_TITLE, LessonKind.DOCUMENT, "Le résumé du cours.", DATA / "pdf" / entry["pdf"])
    return [*videos, sheet]


async def _upload(
    db: AsyncSession,
    storage: S3Storage,
    settings: Settings,
    actor: User,
    lesson_id: Any,
    file: Path,
) -> None:
    content = await asyncio.to_thread(file.read_bytes)
    content_type = CONTENT_TYPES[file.suffix]
    ticket = await media.request_upload(
        db,
        storage,
        settings,
        actor,
        lesson_id,
        UploadRequest(filename=file.name, content_type=content_type, size_bytes=len(content)),
    )
    # trust_env=False: MinIO is on this machine, never behind a proxy.
    async with httpx.AsyncClient(timeout=120, trust_env=False) as http:
        response = await http.post(
            ticket.upload_url,
            data=ticket.fields,
            files={"file": (file.name, content, content_type)},
        )
    response.raise_for_status()
    await media.complete_upload(db, storage, settings, actor, ticket.asset_id)
    await db.commit()


async def create(
    db: AsyncSession, storage: S3Storage, settings: Settings, owner: User
) -> list[str]:
    """Add the courses of ``demo/courses.json``. Returns a report."""
    report: list[str] = []
    for entry in catalogue():
        course = await db.scalar(select(Course).where(Course.title == entry["titre"]))
        # A course that already exists is completed in the name of its owner.
        actor = owner if course is None else await db.get_one(User, course.owner_id)
        if course is None:
            course_id = (
                await studio.create_course(
                    db,
                    actor,
                    CourseCreate(
                        title=entry["titre"],
                        summary=entry["resume"],
                        description=entry["description"],
                        topic=entry["theme"],
                        level=entry["niveau"],
                        tags=entry["tags"],
                    ),
                )
            ).id
            await db.commit()
        else:
            course_id = course.id

        tree = await studio.get_course(db, actor, course_id)
        if not tree.modules:
            tree = await studio.add_module(
                db, actor, course_id, ModuleCreate(title=entry["module"])
            )
            await db.commit()
        module_id = tree.modules[0].id

        added = 0
        for title, kind, body, file in _lessons(entry):
            tree = await studio.get_course(db, actor, course_id)
            lessons = {lesson.title: lesson for m in tree.modules for lesson in m.lessons}
            if title not in lessons:
                tree = await studio.add_lesson(
                    db, actor, module_id, LessonCreate(title=title, kind=kind, body=body)
                )
                await db.commit()
                lessons = {lesson.title: lesson for m in tree.modules for lesson in m.lessons}
            if lessons[title].media is None:
                await _upload(db, storage, settings, actor, lessons[title].id, file)
                added += 1

        if tree.status is not CourseStatus.PUBLISHED:
            await studio.change_status(db, actor, course_id, CourseStatus.PUBLISHED)
            await db.commit()
        report.append(f"{entry['titre']}: {added} file(s) added")
    return report

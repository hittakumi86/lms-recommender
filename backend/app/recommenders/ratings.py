"""A 1 to 5 rating deduced from what a learner did with a course.

The platform has no star rating, and the course's formulas need graded
values, so this project's own convention is::

    3    followed (or only marked as favourite)
   +1    finished
   +0.5  favourite
   ±1    "Utile ?" answers on its lessons: (useful − not useful) / answers

bounded to [1, 5]. It is an assumption to discuss and, later, to evaluate.
"""

from __future__ import annotations

from collections.abc import Collection


def implicit_rating(relations: Collection[str], useful: int = 0, not_useful: int = 0) -> float:
    rating = 3.0
    if "completed" in relations:
        rating += 1.0
    if "favorite" in relations:
        rating += 0.5
    if useful + not_useful:
        rating += (useful - not_useful) / (useful + not_useful)
    return min(max(rating, 1.0), 5.0)

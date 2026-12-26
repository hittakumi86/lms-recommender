"""Implicit neighbourhood: "often followed together with your courses".

Only *who followed what* is used, not ratings. With U(i) the learners of
course i::

    Jaccard(i,j) = |U(i) ∩ U(j)| / |U(i) ∪ U(j)|
    cosine(i,j)  = |U(i) ∩ U(j)| / √(|U(i)| · |U(j)|)

A candidate's score adds the shrunk similarities to the k closest courses of
the learner's history.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import sqrt
from typing import Any

from .base import Context, NotApplicable, Ranking, Scored, top_k
from .neighbourhood import shrink
from .user_knn import NO_HISTORY, NO_NEIGHBOUR


class CoEnrolment:
    def rank(self, context: Context, limit: int, parameters: Mapping[str, Any]) -> Ranking:
        mine = dict(context.profile.ratings)
        if not mine:
            raise NotApplicable(NO_HISTORY)
        learners: dict[str, set[int]] = {}
        for number, row in enumerate(context.community):
            for course in row:
                learners.setdefault(course, set()).add(number)

        scores = [0.0] * len(context.items)
        closest: dict[int, str] = {}
        for index in context.candidates:
            of_candidate = learners.get(context.items[index].id, set())
            close = []
            for followed in sorted(mine):
                of_followed = learners.get(followed, set())
                both = len(of_candidate & of_followed)
                if followed not in context.index or both < parameters["min_support"]:
                    continue
                if parameters["similarity"] == "jaccard":
                    similarity = both / len(of_candidate | of_followed)
                else:
                    similarity = both / sqrt(len(of_candidate) * len(of_followed))
                close.append((shrink(similarity, both, parameters["shrinkage"]), followed))
            close = sorted(close, key=lambda pair: (-pair[0], pair[1]))[: parameters["k"]]
            if close:
                scores[index] = sum(w for w, _ in close)
                closest[index] = close[0][1]
        if not closest:
            raise NotApplicable(NO_NEIGHBOUR)

        order = top_k(scores, list(closest), [item.id for item in context.items], limit)
        return Ranking(
            [
                Scored(
                    i,
                    scores[i],
                    f"Souvent suivi avec « {context.items[context.index[closest[i]]].title} »",
                )
                for i in order
            ],
            "co_enrolment",
        )

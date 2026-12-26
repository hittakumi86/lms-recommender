"""User-KNN: "learners who rate like you enjoyed this course".

    r̂(u,i) = μ_u + Σ_v s̃(u,v) · (r_vi − μ_v) / Σ_v s̃(u,v)

over the k most similar admissible neighbours v who rated course i. Courses
without any neighbour get no prediction; if none has one, popularity takes
over (see ``service.py``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .base import Context, NotApplicable, Ranking, Scored, plural, top_k
from .neighbourhood import mean, shrink, user_similarity

NO_HISTORY = "Aucun cours suivi : impossible de vous comparer aux autres apprenants."
NO_NEIGHBOUR = "Pas assez de notes en commun avec d’autres apprenants."


class UserKNN:
    def rank(self, context: Context, limit: int, parameters: Mapping[str, Any]) -> Ranking:
        mine = dict(context.profile.ratings)
        if not mine:
            raise NotApplicable(NO_HISTORY)
        neighbours = []
        for row in context.community:
            similarity, support = user_similarity(mine, row, parameters["similarity"])
            weight = shrink(similarity, support, parameters["shrinkage"])
            if support >= parameters["min_support"] and weight > 1e-12:
                neighbours.append((weight, row))
        neighbours.sort(key=lambda pair: -pair[0])  # stable: ties keep their order

        my_mean = mean(mine)
        scores = [0.0] * len(context.items)
        used: dict[int, int] = {}
        for index in context.candidates:
            course = context.items[index].id
            nearest = [(w, row) for w, row in neighbours if course in row][: parameters["k"]]
            if nearest:
                total = sum(w for w, _ in nearest)
                offset = sum(w * (row[course] - mean(row)) for w, row in nearest) / total
                scores[index] = my_mean + offset
                used[index] = len(nearest)
        if not used:
            raise NotApplicable(NO_NEIGHBOUR)

        order = top_k(scores, list(used), [item.id for item in context.items], limit)
        return Ranking(
            [
                Scored(
                    i,
                    scores[i],
                    f"Note prédite {predicted(scores[i])} d’après "
                    f"{plural(used[i], 'apprenant proche', 'apprenants proches')}",
                    {"neighbours": float(used[i]), "user_mean": my_mean},
                )
                for i in order
            ],
            "user_knn",
        )


def predicted(score: float) -> str:
    """The prediction as shown to a learner, kept inside the rating scale."""
    return f"{min(max(score, 1.0), 5.0):.1f}/5".replace(".", ",")

"""Item-KNN: "close to courses you rated well".

    r̂(u,i) = μ_u + Σ_j s̃(i,j) · (r_uj − μ_u) / Σ_j s̃(i,j)

over the k courses j rated by u that are most similar to i. The similarity
is the adjusted cosine (ratings centred per learner) computed on the other
learners' ratings.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .base import Context, NotApplicable, Ranking, Scored, top_k
from .neighbourhood import item_similarity, mean, shrink
from .user_knn import NO_HISTORY, NO_NEIGHBOUR, predicted


class ItemKNN:
    def rank(self, context: Context, limit: int, parameters: Mapping[str, Any]) -> Ranking:
        mine = dict(context.profile.ratings)
        if not mine:
            raise NotApplicable(NO_HISTORY)
        my_mean = mean(mine)
        scores = [0.0] * len(context.items)
        used: dict[int, list[tuple[float, str]]] = {}
        for index in context.candidates:
            course = context.items[index].id
            close = []
            for rated in sorted(mine):
                if rated == course or rated not in context.index:
                    continue
                similarity, support = item_similarity(
                    course, rated, context.community, parameters["similarity"]
                )
                weight = shrink(similarity, support, parameters["shrinkage"])
                if support >= parameters["min_support"] and weight > 1e-12:
                    close.append((weight, rated))
            close = sorted(close, key=lambda pair: (-pair[0], pair[1]))[: parameters["k"]]
            if close:
                total = sum(w for w, _ in close)
                scores[index] = my_mean + sum(w * (mine[j] - my_mean) for w, j in close) / total
                used[index] = close
        if not used:
            raise NotApplicable(NO_NEIGHBOUR)

        order = top_k(scores, list(used), [item.id for item in context.items], limit)
        entries = []
        for i in order:
            nearest = context.items[context.index[used[i][0][1]]].title
            entries.append(
                Scored(
                    i,
                    scores[i],
                    f"Note prédite {predicted(scores[i])}, proche de « {nearest} »",
                    {"neighbours": float(len(used[i])), "user_mean": my_mean},
                )
            )
        return Ranking(entries, "item_knn")

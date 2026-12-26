"""The two engines that hybrids combine: content and collaborative.

Each returns a raw score per candidate *that it can score*, with the French
reason it would give. An engine without any signal returns nothing.

* content: TF-IDF cosine between the course and the learner's profile
  (interests and history);
* collaborative, by default implicit item-based: the mean binary cosine
  between the learners of the course and those of each course of the
  history. A course nobody follows has no score; a computed similarity of
  zero is a real score. User-KNN and Item-KNN can be chosen instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import sqrt

from .base import Context, NotApplicable
from .item_knn import ItemKNN
from .tfidf import lexical_space
from .user_knn import UserKNN
from .vectors import explain, relevance_in_space


@dataclass(frozen=True)
class Signal:
    scores: dict[int, float] = field(default_factory=dict)
    reasons: dict[int, str] = field(default_factory=dict)

    def ranked(self, context: Context) -> list[int]:
        """Courses with a positive score, best first (ties by id)."""
        positive = [i for i, score in self.scores.items() if score > 1e-9]
        return sorted(positive, key=lambda i: (-self.scores[i], context.items[i].id))


def content_signal(context: Context) -> Signal:
    try:
        relevance = relevance_in_space(context, lexical_space(context), "both")
    except NotApplicable:
        return Signal()
    return Signal(
        {i: float(relevance.scores[i]) for i in context.candidates},
        {i: explain(context, relevance, i)[0] for i in context.candidates},
    )


def collaborative_signal(context: Context, engine: str) -> Signal:
    if engine == "implicit":
        return _implicit(context)
    ranker = UserKNN() if engine == "user_knn" else ItemKNN()
    parameters = {
        "similarity": "pearson" if engine == "user_knn" else "adjusted_cosine",
        "k": 3,
        "min_support": 2,
        "shrinkage": 2.0,
    }
    try:
        ranking = ranker.rank(context, len(context.items), parameters)
    except NotApplicable:
        return Signal()
    return Signal(
        {entry.index: entry.score for entry in ranking.entries},
        {entry.index: entry.reason for entry in ranking.entries},
    )


def _implicit(context: Context) -> Signal:
    learners: dict[str, set[int]] = {}
    for number, row in enumerate(context.community):
        for course in row:
            learners.setdefault(course, set()).add(number)
    history = [
        (index, learners[context.items[index].id])
        for index, _ in context.history
        if context.items[index].id in learners
    ]
    if not history:
        return Signal()
    signal = Signal()
    for i in context.candidates:
        mine = learners.get(context.items[i].id)
        if not mine:
            continue
        similarities = [
            (len(mine & other) / sqrt(len(mine) * len(other)), index) for index, other in history
        ]
        signal.scores[i] = sum(value for value, _ in similarities) / len(similarities)
        closest = max(similarities, key=lambda pair: pair[0])
        if closest[0] > 0:
            signal.reasons[i] = f"Souvent suivi avec « {context.items[closest[1]].title} »"
    return signal

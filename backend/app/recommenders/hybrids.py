"""Hybrid recommenders (course, chapter 7): content + collaborative + popularity.

* weighted    fixed weights on normalised scores;
* adaptive    weights that move towards collaboration as the history grows;
* switching   content for a short history, collaboration afterwards;
* cascade     content selects, collaboration reorders;
* RRF         fusion of the two ranked lists by rank;
* mixed       the two lists shown together, alternately.

When neither engine has a signal about the learner, popularity takes over
(see ``service.py``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .base import Context, NotApplicable, Ranking, Scored, top_k
from .engines import Signal, collaborative_signal, content_signal
from .fusion import adaptive_weights, combine, min_max, reciprocal_rank_fusion

NO_SIGNAL = "Aucun signal personnel : ni intérêts, ni historique exploitable."
POPULAR_REASON = "Populaire sur la plateforme"
LABELS = {"content": "content_part", "collaborative": "cf_part", "popularity": "popularity_part"}


def _signals(context: Context, parameters: Mapping[str, Any]) -> tuple[Signal, Signal]:
    content = content_signal(context)
    collaborative = collaborative_signal(context, str(parameters["cf_engine"]))
    if not content.scores and not collaborative.scores:
        raise NotApplicable(NO_SIGNAL)
    return content, collaborative


def _popularity(context: Context) -> dict[int, float]:
    return min_max({i: float(context.items[i].learners) for i in context.candidates})


def _ranked(context: Context, scores: Mapping[int, float], limit: int) -> list[int]:
    dense = [scores.get(i, 0.0) for i in range(len(context.items))]
    return top_k(dense, list(scores), [item.id for item in context.items], limit)


def _weighted(
    context: Context,
    limit: int,
    signals: tuple[Signal, Signal],
    weights: Mapping[str, float],
    algorithm: str,
) -> Ranking:
    content, collaborative = signals
    sources = {
        "content": min_max(content.scores),
        "collaborative": min_max(collaborative.scores),
        "popularity": _popularity(context),
    }
    reasons = {"content": content.reasons, "collaborative": collaborative.reasons}
    scores = {i: combine(i, sources, weights) for i in context.candidates}
    entries = []
    for i in _ranked(context, scores, limit):
        parts = {name: source[i] for name, source in sources.items() if i in source}
        main = max(parts, key=lambda name: weights[name] * parts[name], default="popularity")
        reason = reasons.get(main, {}).get(i, POPULAR_REASON)
        details = {LABELS[name]: value for name, value in parts.items()}
        entries.append(Scored(i, scores[i], reason, details))
    return Ranking(entries, algorithm, {f"weight_{n}": round(w, 3) for n, w in weights.items()})


class WeightedHybrid:
    def rank(self, context: Context, limit: int, parameters: Mapping[str, Any]) -> Ranking:
        alpha = float(parameters["alpha"])
        popularity = float(parameters["popularity_weight"])
        weights = {
            "content": (1.0 - popularity) * (1.0 - alpha),
            "collaborative": (1.0 - popularity) * alpha,
            "popularity": popularity,
        }
        signals = _signals(context, parameters)
        return _weighted(context, limit, signals, weights, "hybrid_weighted")


class AdaptiveHybrid:
    def rank(self, context: Context, limit: int, parameters: Mapping[str, Any]) -> Ranking:
        weights = adaptive_weights(
            len(context.history),
            float(parameters["tau"]),
            float(parameters["popularity_weight"]),
        )
        signals = _signals(context, parameters)
        return _weighted(context, limit, signals, weights, "hybrid_adaptive")


class SwitchingHybrid:
    def rank(self, context: Context, limit: int, parameters: Mapping[str, Any]) -> Ranking:
        content, collaborative = _signals(context, parameters)
        mode = "content" if len(context.history) < int(parameters["threshold"]) else "cf"
        signal = content if mode == "content" else collaborative
        own = min_max(signal.scores)
        popularity = _popularity(context)
        # A course the chosen engine cannot score keeps its popularity.
        scores = {i: own.get(i, popularity.get(i, 0.0)) for i in context.candidates}
        entries = [
            Scored(
                i,
                scores[i],
                signal.reasons.get(i, POPULAR_REASON) if i in own else POPULAR_REASON,
            )
            for i in _ranked(context, scores, limit)
        ]
        return Ranking(entries, "hybrid_switching", {"mode": mode})


class CascadeHybrid:
    def rank(self, context: Context, limit: int, parameters: Mapping[str, Any]) -> Ranking:
        content, collaborative = _signals(context, parameters)
        pool = content.ranked(context)[: int(parameters["candidate_pool"])]
        if not pool:
            raise NotApplicable("Le filtrage par contenu ne retient aucun cours.")
        cf = collaborative.scores
        # Courses without a collaborative score keep their content order, after.
        order = sorted(
            pool,
            key=lambda i: (
                i not in cf,
                -cf.get(i, 0.0),
                -content.scores[i],
                context.items[i].id,
            ),
        )[:limit]
        entries = []
        for i in order:
            reason = collaborative.reasons.get(i) or content.reasons[i]
            details = {"content_part": content.scores[i]}
            if i in cf:
                details["cf_part"] = cf[i]
            entries.append(Scored(i, cf.get(i, 0.0), reason, details))
        return Ranking(entries, "hybrid_cascade")


class RRFHybrid:
    def rank(self, context: Context, limit: int, parameters: Mapping[str, Any]) -> Ranking:
        content, collaborative = _signals(context, parameters)
        depth = int(parameters["depth"])
        lists = [content.ranked(context)[:depth], collaborative.ranked(context)[:depth]]
        fused = reciprocal_rank_fusion(lists, float(parameters["rrf_k"]))
        if not fused:
            raise NotApplicable("Aucun cours du catalogue ne correspond à ce profil.")
        entries = []
        for i in _ranked(context, fused, limit):
            if i in lists[0] and i in lists[1]:
                reason = "Proposé à la fois par le contenu et par les autres apprenants"
            elif i in lists[0]:
                reason = content.reasons[i]
            else:
                reason = collaborative.reasons[i]
            entries.append(Scored(i, fused[i], reason))
        return Ranking(entries, "hybrid_rrf")


class MixedHybrid:
    def rank(self, context: Context, limit: int, parameters: Mapping[str, Any]) -> Ranking:
        content, collaborative = _signals(context, parameters)
        queues = [
            ("Pour vous", content.ranked(context), content.reasons),
            ("Les autres apprenants", collaborative.ranked(context), collaborative.reasons),
        ]
        entries: list[Scored] = []
        taken: set[int] = set()
        turn = 0
        while len(entries) < limit and any(set(queue) - taken for _, queue, _ in queues):
            label, queue, reasons = queues[turn % 2]
            turn += 1
            index = next((i for i in queue if i not in taken), None)
            if index is None:
                continue
            taken.add(index)
            reason = f"{label} : {reasons.get(index, 'proche de vos choix')}"
            entries.append(Scored(index, 1.0 / (len(entries) + 1), reason))
        if not entries:
            raise NotApplicable("Aucun cours du catalogue ne correspond à ce profil.")
        return Ranking(entries, "hybrid_mixed")

"""Pedagogical rules: level, prerequisites, progression.

No learning from data: explicit, explainable rules. The platform stores no
prerequisite list, so this project's convention is that *topic and level*
stand for it::

    a course of level L in topic t is open when L is the first level, or the
    learner has finished a course of level L − 1 (or more) in t, or their
    declared level is at least L.

The declared level is the one chosen in the lab, else the account's one.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .base import Context, NotApplicable, Ranking, Scored, top_k
from .text import tokens

LEVELS = {"beginner": 1, "intermediate": 2, "advanced": 3}
NAMES = {1: "débutant", 2: "intermédiaire", 3: "avancé"}


def declared_level(context: Context, parameters: Mapping[str, Any]) -> int:
    """0 when nothing was declared."""
    chosen = str(parameters["learner_level"])
    if chosen == "profile":
        chosen = context.profile.level or ""
    return LEVELS.get(chosen, 0)


def finished_levels(context: Context) -> dict[str, int]:
    """Highest level finished in each topic."""
    done: dict[str, int] = {}
    for index, entry in context.history:
        item = context.items[index]
        if entry.completed:
            done[item.topic] = max(done.get(item.topic, 0), LEVELS.get(item.level, 1))
    return done


def is_open(level: int, topic: str, done: Mapping[str, int], declared: int) -> bool:
    return level <= max(1, declared, done.get(topic, 0) + 1)


class LevelRules:
    """Keep the courses whose prerequisites are met, at the learner's level first."""

    def rank(self, context: Context, limit: int, parameters: Mapping[str, Any]) -> Ranking:
        declared = declared_level(context, parameters)
        done = finished_levels(context)
        followed = {context.items[index].topic for index, _ in context.history}
        wanted = {word for interest in context.profile.interests for word in tokens(interest)}

        scores = [0.0] * len(context.items)
        reasons: dict[int, str] = {}
        details: dict[int, dict[str, float]] = {}
        for i in context.candidates:
            item = context.items[i]
            level = LEVELS.get(item.level, 1)
            if not is_open(level, item.topic, done, declared):
                continue
            target = max(1, declared, min(done.get(item.topic, 0) + 1, 3))
            fit = max(0.0, 1.0 - 0.5 * abs(level - target))
            words = set(tokens(" ".join((item.title, item.topic, *item.tags))))
            interest = 1.0 if wanted & words else 0.0
            history = 1.0 if item.topic in followed else 0.0
            scores[i] = fit + interest + history
            details[i] = {"level_fit": fit, "interest_match": interest, "same_topic": history}
            why = [f"Niveau {NAMES[level]}, prérequis satisfaits"]
            if history:
                why.append(f"thème « {item.topic} » déjà suivi")
            if interest:
                why.append("correspond à vos intérêts")
            reasons[i] = " ; ".join(why)
        if not reasons:
            raise NotApplicable("Aucun cours ouvert à votre niveau.")

        # Equal rule scores: the most followed course first.
        order = sorted(
            reasons, key=lambda i: (-scores[i], -context.items[i].learners, context.items[i].id)
        )
        return Ranking(
            [Scored(i, scores[i], reasons[i], details[i]) for i in order[:limit]], "level_rules"
        )


class Progression:
    """The next step in each topic the learner has started."""

    def rank(self, context: Context, limit: int, parameters: Mapping[str, Any]) -> Ranking:
        if not context.history:
            raise NotApplicable("Aucun cours suivi : pas de progression à prolonger.")
        declared = declared_level(context, parameters)
        done = finished_levels(context)
        current: dict[str, int] = {}
        for index, _ in context.history:
            item = context.items[index]
            current[item.topic] = max(current.get(item.topic, 0), LEVELS.get(item.level, 1))

        scores = [0.0] * len(context.items)
        reasons: dict[int, str] = {}
        for i in context.candidates:
            item = context.items[i]
            level = LEVELS.get(item.level, 1)
            if item.topic not in current or not is_open(level, item.topic, done, declared):
                continue
            if item.topic in done and level == done[item.topic] + 1:
                scores[i] = 3.0
                reasons[i] = f"Étape suivante en « {item.topic} » : niveau {NAMES[level]}"
            elif level == current[item.topic]:
                scores[i] = 2.0
                reasons[i] = f"Pour consolider « {item.topic} » au niveau {NAMES[level]}"
        if not reasons:
            raise NotApplicable("Aucune suite disponible dans les thèmes que vous suivez.")

        ids = [item.id for item in context.items]
        order = top_k(scores, list(reasons), ids, limit)
        return Ranking([Scored(i, scores[i], reasons[i]) for i in order], "progression")

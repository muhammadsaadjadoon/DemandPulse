"""Walks through history week by week, exactly as the strategies would have lived it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np

from .data import Series
from .drift import Detector, locate
from .learn import Frame, Model

POLICIES = {"naive": "Last week again", "static": "Static", "rolling": "Rolling", "growing": "Growing", "adaptive": "Adaptive"}
SETTLE = 28  # until then the detector rests, because the new model is still learning


@dataclass
class Plan:
    """What the user can choose."""

    horizon: int = 7
    train_days: int = 730
    window_days: int = 365
    every_days: int = 28
    learner: str = "ridge"
    detector: str = "shape"
    limit: float | None = None

    def dict(self) -> dict:
        return asdict(self)


@dataclass
class Trail:
    """One strategy's life: its forecasts and every time it was trained."""

    p: np.ndarray  # log forecasts per day, NaN before the start
    trained: list[dict] = field(default_factory=list)
    scores: list[tuple[int, float]] = field(default_factory=list)
    alarms: list[dict] = field(default_factory=list)
    model: Model | None = None


def held_out(f: Frame, plan: Plan, start: int, stop: int) -> np.ndarray:
    """Errors on the last part of the training days, from a model that had not seen them."""
    span = stop - start
    test = min(182, max(56, span // 4))
    cut = stop - test
    out = []
    try:
        m = Model(plan.learner).fit(f, start, cut)
    except ValueError:
        return np.array([])
    for o in range(cut, stop, plan.horizon):
        h = min(plan.horizon, stop - o)
        out.append(f.z[o : o + h] - m.predict(f, o, h))
    return np.concatenate(out) if out else np.array([])


def spread_of(e: np.ndarray) -> float:
    e = e[np.isfinite(e)]
    if len(e) < 10:
        return 0.2
    return float(max(1.4826 * np.median(np.abs(e - np.median(e))), 0.02))


def walk(s: Series, plan: Plan, policy: str, tell: Callable[[float], None] | None = None) -> Trail:
    f = Frame(s, plan.horizon)
    n, h = len(s), plan.horizon
    first = plan.train_days
    trail = Trail(np.full(n, np.nan))
    origins = range(first, n, h)
    if policy == "naive":
        for o in origins:
            for t in range(o, min(o + h, n)):
                back = t - 7 * ((t - o) // 7 + 1)
                while back >= 0 and not np.isfinite(f.z[back]):
                    back -= 7
                if back >= 0:
                    trail.p[t] = f.z[back]
        return trail

    model = Model(plan.learner).fit(f, 0, first)
    trail.trained.append({"at": first, "from": 0, "why": "start"})
    detector = Detector(plan.detector, plan.limit)
    reference = held_out(f, plan, 0, first) if policy == "adaptive" else np.array([])
    spread = spread_of(reference)
    since, change, settled = first, None, 0  # since: first day whose errors count for the next alarm
    last = first
    for step, o in enumerate(origins):
        if tell and step % 8 == 0:
            tell((o - first) / max(1, n - first))
        if o > first:
            if policy == "rolling" and o - last >= plan.every_days:
                start = max(0, o - plan.window_days)
                model, last = Model(plan.learner).fit(f, start, o), o
                trail.trained.append({"at": o, "from": start, "why": "schedule"})
            elif policy == "growing" and o - last >= plan.every_days:
                model, last = Model(plan.learner).fit(f, 0, o), o
                trail.trained.append({"at": o, "from": 0, "why": "schedule"})
            elif policy == "adaptive":
                e = f.z[since:o] - trail.p[since:o]
                day = f.weekday[since:o]
                level = detector.score(e, day, reference, spread)
                trail.scores.append((o, level))
                if level > detector.limit:
                    back = min(len(e), 180)
                    change = since + len(e) - back + locate(e[-back:], day[-back:], spread)
                    trail.alarms.append({"at": o, "change": change, "score": level})
                    why, settled = "alarm", o + SETTLE
                elif o < settled:
                    why = "follow-up"  # the first weeks after a change teach the most
                elif o - last >= plan.every_days:
                    why = "schedule"
                else:
                    why = ""
                if why:
                    model, last = Model(plan.learner).fit(f, 0, o, change), o
                    trail.trained.append({"at": o, "from": change or 0, "why": why})
                if o <= settled:
                    since = o
        if np.isfinite(f.level[o]):
            m = min(h, n - o)
            trail.p[o : o + m] = model.predict(f, o, m)
    trail.model = model
    if tell:
        tell(1.0)
    return trail

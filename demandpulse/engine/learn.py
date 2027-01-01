"""The forecasting model. Every strategy uses this same model, so that only the training data differs.

It works on the log of demand, relative to the average of the last four weeks. That average is known when
the forecast is made, so even a model that is never retrained follows the overall level. What it cannot
follow is a change of the weekly or yearly rhythm, and that is what the study is about.
"""

from __future__ import annotations

import numpy as np

from .data import Series

TRUST = 7.0
LEARNERS = {"ridge": "Linear", "trees": "Boosted trees"}


def trailing_mean(z: np.ndarray, width: int) -> np.ndarray:
    """out[t] = mean of z[t-width:t], from values strictly before t."""
    ok = np.isfinite(z)
    total = np.concatenate([[0.0], np.cumsum(np.where(ok, z, 0.0))])
    count = np.concatenate([[0], np.cumsum(ok)])
    at = np.arange(len(z) + 1)
    low = np.maximum(at - width, 0)
    n = count[at] - count[low]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (total[at] - total[low]) / n
    out[(n < 0.4 * width) | (at < width)] = np.nan
    return out


class Frame:
    """Everything that is needed to build training rows and forecasts without looking ahead."""

    def __init__(self, s: Series, horizon: int):
        self.horizon = horizon
        self.n = len(s)
        self.z = np.log1p(s.y)
        # four whole weeks, so that the weekday mix is always the same
        self.level = trailing_mean(self.z, 28)
        self.recent = trailing_mean(self.z, 7)
        self.long = trailing_mean(self.z, 182)
        extra = np.arange(self.n + horizon)
        first = int(s.days[0].astype(int))
        self.weekday = (first + extra + 3) % 7
        angle = 2 * np.pi * (first + extra) / 365.2425
        self.year = np.column_stack([f(k * angle) for k in (1, 2, 3) for f in (np.sin, np.cos)])
        # one fixed lead per day, spread evenly and not tied to the weekday
        self.lead = np.random.default_rng(1).integers(1, horizon + 1, self.n)

    def row(self, target: np.ndarray, origin: np.ndarray) -> np.ndarray:
        """Features of the days ``target`` as known at the start of day ``origin``."""
        level = self.level[origin]
        drift = np.nan_to_num(self.recent[origin] - level)
        slow = np.nan_to_num(level - self.long[origin])
        return np.column_stack([np.eye(7)[self.weekday[target]], self.year[target], drift, slow])


class Model:
    """Weighted ridge regression, or gradient boosted trees on the same columns."""

    def __init__(self, learner: str = "ridge"):
        self.learner = learner
        self.fit_ = None
        self.spread = 1.0

    def fit(self, f: Frame, start: int, stop: int, change: int | None = None, trust: float = TRUST) -> Model:
        """Learns from the days [start, stop).

        ``change``: the day on which the weekly shape changed. The yearly wave is still learned from all days,
        but the weekdays get a correction that only the days after the change can teach. ``trust`` is how many
        days of evidence the old shape is worth, so the correction grows as new days arrive.
        """
        s = np.arange(max(start, 1), stop)
        o = s - f.lead[s] + 1
        keep = o > 0
        s, o = s[keep], o[keep]
        keep = np.isfinite(f.z[s]) & np.isfinite(f.level[o])
        s, o = s[keep], o[keep]
        if len(s) < 28:
            raise ValueError("not enough days to learn from")
        X, t = f.row(s, o), f.z[s] - f.level[o]
        # less than about a year cannot teach a yearly wave
        self.yearly = s[-1] - s[0] >= 360
        if not self.yearly:
            X[:, 7:13] = 0
        new = np.zeros(len(s), bool) if change is None else s >= change
        if self.learner == "ridge":
            A = np.column_stack([X, X[:, :7] * new[:, None]])
            penalty = np.diag([1.0] * 7 + [4.0] * 6 + [8.0] * 2 + [trust / 7] * 7)
            w = np.ones(len(s))
            for _ in range(4):  # odd days count less, so that holidays do not bend the week
                W = A * w[:, None]
                b = np.linalg.solve(W.T @ A + penalty, W.T @ t)
                r = np.abs(t - A @ b)
                w = np.minimum(1, 2.0 * (1.4826 * np.median(r) + 1e-6) / np.maximum(r, 1e-9))
            self.fit_ = b[:15].copy()
            self.fit_[:7] += b[15:]
        else:
            from sklearn.ensemble import HistGradientBoostingRegressor

            w = np.ones(len(s))
            if change is not None and new.any() and not new.all():
                w[~new] = min(1.0, trust / (~new).sum())
            self.fit_ = HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=60, learning_rate=0.12, max_leaf_nodes=10, min_samples_leaf=15, l2_regularization=1.0, random_state=0
            ).fit(np.column_stack([f.weekday[s], X[:, 7:]]), t, sample_weight=w)
        return self

    def predict(self, f: Frame, origin: int, h: int | None = None) -> np.ndarray:
        """Log demand of the next ``h`` days, seen from the start of day ``origin``."""
        target = np.arange(origin, origin + (h or f.horizon))
        X = f.row(target, np.full(len(target), origin))
        if not self.yearly:
            X[:, 7:13] = 0
        if self.learner == "ridge":
            return f.level[origin] + X @ self.fit_
        return f.level[origin] + self.fit_.predict(np.column_stack([f.weekday[target], X[:, 7:]]))

"""Invented demand with changes at known dates. It is how the detectors are checked."""

from __future__ import annotations

import numpy as np

from .data import Series

KINDS = ("none", "sudden", "gradual", "level")
SHAPES = np.log(
    np.array(
        [
            [1.17, 1.25, 1.24, 1.18, 1.06, 0.58, 0.52],  # commuters
            [0.97, 1.12, 1.14, 1.06, 0.97, 0.93, 0.81],  # mixed week
            [0.82, 0.84, 0.90, 0.98, 1.20, 1.33, 0.93],  # shops
            [0.75, 0.80, 0.86, 0.95, 1.15, 1.42, 1.07],  # restaurants
            [1.30, 1.12, 1.05, 1.00, 0.95, 0.85, 0.73],  # start of the week
        ]
    )
)


def invent(seed: int = 7, kind: str = "sudden", years: float = 5.0, changes: int = 1, noise: float = 0.13) -> Series:
    """Level, yearly wave, weekly shape, rough weather and odd days. Only the weekly shape (or the level) changes."""
    rng = np.random.default_rng(seed)
    n = int(years * 365)
    days = np.datetime64("2019-01-07") + np.arange(n).astype("timedelta64[D]")
    weekday = np.arange(n) % 7
    level = np.log(rng.uniform(200, 3000)) + np.cumsum(rng.normal(0, 0.0035, n))
    phase = rng.uniform(0, 2 * np.pi)
    wave = rng.uniform(0.1, 0.35) * np.sin(2 * np.pi * np.arange(n) / 365.25 + phase)
    order = rng.permutation(len(SHAPES))
    shape = np.tile(SHAPES[order[0]] - SHAPES[order[0]].mean(), (n, 1))
    truth: list[dict] = []
    if kind != "none":
        edges = np.linspace(2.3 * 365, n - 200, changes + 1)
        for k in range(changes):
            at = int(rng.uniform(edges[k], max(edges[k] + 1, edges[k + 1] - (120 if changes > 1 else 0))))
            if kind == "level":
                level[at:] += rng.choice([-1, 1]) * rng.uniform(0.25, 0.5)
            else:
                new = SHAPES[order[(k + 1) % len(SHAPES)]]
                new = new - new.mean()
                ramp = np.clip((np.arange(n) - at) / (90 if kind == "gradual" else 1), 0, 1)[:, None]
                shape = shape * (1 - ramp) + new * ramp
            truth.append({"at": at, "day": str(days[at]), "kind": kind})
    e = np.zeros(n)
    weather = 1 + 0.35 * np.sin(2 * np.pi * np.arange(n) / 365.25 + rng.uniform(0, 2 * np.pi))  # some seasons are rougher
    shocks = rng.standard_t(5, n) * noise * 0.8 * weather
    for t in range(1, n):
        e[t] = 0.25 * e[t - 1] + shocks[t]
    for day in rng.choice(n, int(n / 365 * 9), replace=False):  # holidays and other odd days
        e[day : day + rng.choice([1, 1, 2, 4])] += rng.choice([-1, -1, -1, 1]) * rng.uniform(0.2, 0.9)
    y = np.round(np.exp(level + wave + shape[np.arange(n), weekday] + e))
    return Series(f"Invented, {kind}", "orders", days.astype("datetime64[D]"), y, [], truth)

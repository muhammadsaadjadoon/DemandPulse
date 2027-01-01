"""Four drift detectors. Each one reads the errors of the model in use, and nothing from the future.

``Weekly shape`` asks if the errors depend on the weekday. The other three are classic: Page-Hinkley
(Page 1954, Hinkley 1971), ADWIN (Bifet and Gavalda 2007) and a two-window Kolmogorov-Smirnov test.
Thresholds were set once on invented series (scripts/calibrate.py) and are not tuned to any real file.
"""

from __future__ import annotations

import numpy as np

DETECTORS = {"shape": "Weekly shape", "ph": "Page-Hinkley", "adwin": "ADWIN", "ks": "KS windows"}
LIMITS = {"shape": 4.5, "ph": 80.0, "adwin": 1.4, "ks": 2.0}
WINDOW = 28


def shape_score(e: np.ndarray, weekday: np.ndarray, spread: float) -> float:
    """How strongly the errors of a window depend on the weekday. About 1 when they do not.

    Each week is left out once and the smallest result counts, so that one holiday week cannot raise the alarm.
    """
    ok = np.isfinite(e)
    if ok.sum() < 18:
        return 0.0
    x, week = np.clip(e / spread, -4, 4), (len(e) - 1 - np.arange(len(e))) // 7
    worst = np.inf
    for out in range(int(week.max()) + 1):
        keep = ok & (week != out)
        v, d = x[keep], weekday[keep]
        n = np.bincount(d, minlength=7)
        mean = np.bincount(d, v, minlength=7) / np.maximum(n, 1)
        worst = min(worst, float((n * (mean - v.mean()) ** 2).sum() / 6))
    return worst


class Detector:
    """Fed once per check with all errors since the model in use was trained."""

    def __init__(self, kind: str, limit: float | None = None):
        self.kind = kind
        self.limit = LIMITS[kind] if limit is None else limit

    def score(self, e: np.ndarray, weekday: np.ndarray, reference: np.ndarray, spread: float) -> float:
        """A number that raises the alarm when it passes the limit. ``reference``: errors the model made on data it had not seen."""
        if self.kind == "shape":
            return shape_score(e[-WINDOW:], weekday[-WINDOW:], spread)
        now = np.abs(e[np.isfinite(e)]) / spread
        ref = np.abs(reference[np.isfinite(reference)]) / spread
        now, ref = np.minimum(now, 5), np.minimum(ref, 5)
        if len(now) < 14 or len(ref) < 30:
            return 0.0
        if self.kind == "ph":
            steps = np.cumsum(now - ref.mean() - 0.25)
            return float(steps[-1] - min(0.0, steps.min()))
        if self.kind == "adwin":
            x = np.concatenate([ref, now])[-400:]
            n = len(x)
            cut = np.arange(20, n - 13)
            if not len(cut):
                return 0.0
            total = np.cumsum(x)
            left, right = total[cut - 1] / cut, (total[-1] - total[cut - 1]) / (n - cut)
            m = 1 / (1 / cut + 1 / (n - cut))
            d = np.log(2 * np.log(n) / 0.002)
            bound = np.sqrt(2 / m * x.var() * d) + 2 / (3 * m) * d
            return float(((right - left) / bound).max())
        from scipy.stats import ks_2samp

        p = ks_2samp(now[-WINDOW:], ref, alternative="less").pvalue  # only errors that became larger
        return float(-np.log10(max(p, 1e-12)) / 3.0)


def locate(e: np.ndarray, weekday: np.ndarray, spread: float, least: int = 14) -> int:
    """Where the change most likely began: the split after which a new weekly shape explains the most."""
    ok = np.isfinite(e)
    x = np.where(ok, np.clip(e / spread, -4, 4), 0.0)
    best, at = -np.inf, max(0, len(e) - WINDOW)
    for cut in range(0, max(1, len(e) - least + 1)):
        part, day, good = x[cut:], weekday[cut:], ok[cut:]
        n = np.bincount(day[good], minlength=7)
        total = np.bincount(day[good], part[good], minlength=7)
        gain = float((total**2 / np.maximum(n, 1)).sum()) - 2.0 * np.log(max(len(part), 2))
        # errors explained after the cut count for the change, errors before it count against an early cut
        if gain > best:
            best, at = gain, cut
    return at

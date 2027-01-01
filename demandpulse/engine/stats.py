"""Error measures, and the test that says if a difference between two strategies is more than luck."""

from __future__ import annotations

import numpy as np
from scipy import stats


def scores(y: np.ndarray, p: np.ndarray, scale: float) -> dict:
    """MAE, its share of demand (WAPE), and MASE: the error relative to 'same as last week'."""
    ok = np.isfinite(y) & np.isfinite(p)
    if not ok.any():
        return {"mae": float("nan"), "wape": float("nan"), "mase": float("nan"), "bias": float("nan"), "days": 0}
    e = p[ok] - y[ok]
    mae = float(np.abs(e).mean())
    return {
        "mae": mae,
        "wape": float(np.abs(e).sum() / max(y[ok].sum(), 1e-9)),
        "mase": mae / scale if scale > 0 else float("nan"),
        "bias": float(e.sum() / max(y[ok].sum(), 1e-9)),
        "days": int(ok.sum()),
    }


def diebold_mariano(a: np.ndarray, b: np.ndarray, lag: int = 4) -> dict:
    """Is the loss of ``a`` different from the loss of ``b``? One value per forecast round.

    Diebold and Mariano (1995) with Bartlett weights for losses that stick together in time, and the
    small-sample correction of Harvey, Leybourne and Newbold (1997).
    """
    d = (a - b)[np.isfinite(a) & np.isfinite(b)]
    n = len(d)
    if n < 10 or np.allclose(d, 0):
        return {"gain": 0.0, "low": 0.0, "high": 0.0, "p": 1.0, "rounds": n}
    lag = min(lag, n // 4)
    c = d - d.mean()
    var = float(c @ c) / n
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * float(c[k:] @ c[:-k]) / n
    se = np.sqrt(max(var, 1e-18) / n) * np.sqrt(n / (n - 1))
    t = d.mean() / se
    half = stats.t.ppf(0.975, n - 1) * se
    return {"gain": float(-d.mean()), "low": float(-d.mean() - half), "high": float(-d.mean() + half), "p": float(2 * stats.t.sf(abs(t), n - 1)), "rounds": n}


def holm(p: list[float]) -> list[float]:
    """Holm's correction for asking several questions at once."""
    order = np.argsort(p)
    out, worst = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, min(1.0, (len(p) - rank) * p[i]))
        out[i] = worst
    return out

"""What the window is looking at. Every chart reads it and listens to it, which keeps them together."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QObject, Signal

from ..engine.data import Series
from ..engine.study import Study, month_shapes
from ..engine.walk import POLICIES

MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def nice_day(d: np.datetime64, year: bool = True) -> str:
    y, m, day = str(d.astype("datetime64[D]")).split("-")
    return f"{int(day)} {MONTHS[int(m) - 1]}" + (f" {y}" if year else "")


def short(v: float) -> str:
    """Axis numbers: 950, 1,200, 12k, 3.4M."""
    if not np.isfinite(v):
        return ""
    a = abs(v)
    if a >= 1e6:
        return f"{v / 1e6:.1f}".rstrip("0").rstrip(".") + "M"
    if a >= 1e4:
        return f"{v / 1e3:.1f}".rstrip("0").rstrip(".") + "k"
    return f"{v:,.0f}" if a >= 10 or v == int(v) else f"{v:.2g}"


class State(QObject):
    opened = Signal()  # another series
    studied = Signal()  # new results
    ranged = Signal()  # other days in view
    hovered = Signal()
    shown = Signal()  # other strategies visible
    themed = Signal()

    def __init__(self):
        super().__init__()
        self.series: Series | None = None
        self.study: Study | None = None
        self.months: list[dict] = []
        self.t0, self.t1 = 0.0, 1.0
        self.hover: int | None = None
        self.visible = {k: k in ("static", "rolling", "adaptive") for k in POLICIES}
        self.smooth: dict[str, np.ndarray] = {}

    @property
    def end(self) -> int:
        """One past the last day that can be shown."""
        n = len(self.series) if self.series else 1
        return n + (len(self.study.ahead["days"]) if self.study else 0)

    def open(self, s: Series) -> None:
        self.series, self.study = s, None
        self.months = month_shapes(s)
        self.hover = None
        self.smooth = {"actual": centred(s.y)}
        self.t0, self.t1 = 0.0, float(len(s))
        self.opened.emit()
        self.ranged.emit()

    def set_study(self, st: Study) -> None:
        whole = self.series is not None and self.t1 >= len(self.series) - 1 and self.t0 <= 0
        self.study = st
        self.smooth = {"actual": centred(st.series.y)}
        for k, t in st.trails.items():
            p = np.expm1(t.p)
            p[~np.isfinite(st.series.y)] = np.nan
            self.smooth[k] = centred(p)
        if whole:
            self.t1 = float(self.end)
        self.studied.emit()
        self.ranged.emit()

    def look(self, a: float, b: float) -> None:
        end = float(self.end)
        width = min(end, max(21.0, b - a))
        a = min(max(0.0, a if b - a >= 21 else (a + b - width) / 2), end - width)
        if (a, a + width) != (self.t0, self.t1):
            self.t0, self.t1 = a, a + width
            self.ranged.emit()

    def point(self, day: int | None) -> None:
        if day is not None and not 0 <= day < self.end:
            day = None
        if day != self.hover:
            self.hover = day
            self.hovered.emit()

    def toggle(self, k: str, on: bool) -> None:
        self.visible[k] = on
        self.shown.emit()

    def date(self, i: int) -> np.datetime64:
        return self.series.days[0] + np.timedelta64(int(i), "D")


def centred(y: np.ndarray, width: int = 7) -> np.ndarray:
    """Weekly average around each day. Weeks with less than five usable days are left out."""
    ok = np.isfinite(y)
    k = np.ones(width)
    n = np.convolve(ok, k, "same")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.convolve(np.where(ok, y, 0), k, "same") / n
    out[n < 5] = np.nan
    return out

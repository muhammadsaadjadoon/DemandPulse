"""The charts of the five workspaces, and the filmstrip."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QPainter, QPainterPath, QPen, QPolygonF

from ..engine.drift import DETECTORS
from ..engine.study import WEEK
from ..engine.walk import POLICIES
from . import theme as th
from .plot import Chart, TimeChart, text, width_of
from .state import MONTHS, State, nice_day, short

DASH = {"growing": [5.0, 3.0], "naive": [1.0, 2.5]}
DAYS = [d[:3] for d in WEEK]


def pen_of(k: str, width: float = 2.0) -> QPen:
    pen = QPen(th.col(k), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.RoundJoin)
    if k in DASH:
        pen.setDashPattern(DASH[k])
    return pen


def card(p: QPainter, x: float, y: float, rows: list[tuple[str | None, str, str]], head: str, box: QRectF) -> None:
    """A small floating table beside the pointer."""
    w = max([width_of(head, 13, 600)] + [width_of(a, 13) + width_of(b, 13, 600) + 46 for _, a, b in rows]) + 24
    h = 34 + 21 * len(rows)
    left = x + 14 if x + 14 + w < box.right() else x - 14 - w
    top = min(max(y, box.top() + 4), max(box.top() + 4, box.bottom() - h - 4))
    path = QPainterPath()
    path.addRoundedRect(QRectF(left, top, w, h), 7, 7)
    p.fillPath(path, th.col("raise", 0.97))
    p.setPen(QPen(th.col("line"), 1))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(path)
    text(p, left + 12, top + 21, head, "text", 13, 600)
    for i, (key, a, b) in enumerate(rows):
        yy = top + 42 + 21 * i
        if key:
            p.setPen(pen_of(key, 3))
            p.drawLine(QPointF(left + 12, yy - 4), QPointF(left + 26, yy - 4))
        text(p, left + 34, yy, a, "soft", 13)
        text(p, left + w - 12, yy, b, "text", 13, 600, "right")


class Timeline(TimeChart):
    """Demand, the forecasts that were made for it, and the changes."""

    title, top = "Demand and forecasts", 36.0

    def __init__(self, state: State):
        super().__init__(state, 260)
        self.setAccessibleName("Demand over time with forecasts and detected changes")

    def paint(self, p: QPainter, w: float, h: float) -> None:
        s, st = self.state, self.state.study
        if not s.series:
            return
        self.frame(w, h)
        a, b = self.slice()
        t = np.arange(a, b)
        y = s.series.y[a:b]
        wide = s.t1 - s.t0 > 420
        top = np.nanmax(y) if np.isfinite(y).any() else 1.0
        tail = s.t1 > len(s.series) and st is not None and st.ahead["days"]
        if tail:
            top = max(top, max(st.ahead["high"]))
        self.low, self.high = 0.0, float(top) * 1.04 or 1.0
        self.value_axis(p)
        self.time_axis(p)
        p.save()
        p.setClipRect(self.box.adjusted(-1, -30, 1, 1))
        if st:
            edge = float(self.x(st.first - 0.5))
            if edge > self.box.left():
                right = min(edge, self.box.right())
                p.fillRect(QRectF(self.box.left(), self.box.top(), right - self.box.left(), self.box.height()), th.col("shade", 0.045))
                if right - self.box.left() > 130:
                    text(p, self.box.left() + 10, self.box.top() + 20, "First training", "faint", 12.5)
        if s.t1 - s.t0 < 200:
            for d in t[s.series.weekday[a:b] == 5]:
                x0, x1 = float(self.x(d - 0.5)), float(self.x(d + 1.5))
                p.fillRect(QRectF(x0, self.box.top(), x1 - x0, self.box.height()), th.col("shade", 0.035))
        self.change_marks(p, labels=True)
        p.setClipRect(self.box.adjusted(-1, -4, 1, 1))
        if wide:
            n = len(t)
            low, high = np.full(n, np.nan), np.full(n, np.nan)
            for k in range(-3, 4):
                v = np.full(n, np.nan)
                src = t + k
                ok = (src >= 0) & (src < len(s.series))
                v[ok] = s.series.y[src[ok]]
                low, high = np.fmin(low, v), np.fmax(high, v)
            step = max(1, int((s.t1 - s.t0) / self.box.width()))
            self.band(p, t[::step], low[::step], high[::step], th.col("actual", 0.15))
            self.line(p, t, s.smooth["actual"][a:b], QPen(th.col("actual"), 1.6))
        elif st and st.advice in s.visible and s.visible[st.advice]:
            self.band(p, t, st.low[a:b], st.high[a:b], th.col(st.advice, 0.17))
        if st:
            for k in ("naive", "static", "growing", "rolling", "adaptive"):
                if s.visible[k]:
                    v = s.smooth[k][a:b] if wide else np.expm1(st.trails[k].p[a:b])
                    self.line(p, t, v, pen_of(k, 1.7 if wide else 1.9))
        if not wide:
            self.line(p, t, y, QPen(th.col("actual"), 2.0))
            if (s.t1 - s.t0) < 130:
                p.setPen(QPen(th.col("canvas"), 1.5))
                p.setBrush(th.col("actual"))
                for d, v in zip(t, y, strict=True):
                    if np.isfinite(v):
                        p.drawEllipse(QPointF(float(self.x(d)), float(self.y(v))), 3.6, 3.6)
        if tail:
            n = len(s.series)
            ft = np.arange(n, n + len(st.ahead["days"]))
            p.fillRect(QRectF(float(self.x(n - 0.5)), self.box.top(), self.box.right(), self.box.height()), th.col(st.advice, 0.08))
            self.band(p, ft, np.array(st.ahead["low"]), np.array(st.ahead["high"]), th.col(st.advice, 0.3))
            self.line(p, ft, np.array(st.ahead["mid"]), pen_of(st.advice, 2.4))
        p.restore()
        x = self.pointer(p)
        if x is not None:
            self.tip(p, x, wide)

    def tip(self, p: QPainter, x: float, wide: bool) -> None:
        s, st, d = self.state, self.state.study, self.state.hover
        n = len(s.series)
        rows: list = []
        fmt = lambda v: f"{v:,.0f}" if np.isfinite(v) else "missing"  # noqa: E731
        if d < n:
            rows.append(("actual", "Real", fmt(s.series.y[d])))
            p.setBrush(th.col("actual"))
        if st:
            for k in POLICIES:
                if s.visible[k] and d < n and np.isfinite(st.trails[k].p[d]):
                    rows.append((k, POLICIES[k], fmt(float(np.expm1(st.trails[k].p[d])))))
            if d >= n:
                i = d - n
                rows += [(st.advice, "Forecast", fmt(st.ahead["mid"][i])), (None, "80% range", f"{st.ahead['low'][i]:,.0f} to {st.ahead['high'][i]:,.0f}")]
        card(p, x, self.box.top() + 26, rows, f"{DAYS[(int(s.date(d).astype(int)) + 3) % 7]} {nice_day(s.date(d))}", self.box)


class Overview(TimeChart):
    """The whole history in one thin strip, with a window that can be moved."""

    title, top, bottom = "Overview", 6.0, 6.0

    def __init__(self, state: State):
        super().__init__(state, 54)
        self.setFixedHeight(54)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAccessibleName("Whole history. Drag to choose the days in view")

    def x(self, t):
        return self.box.left() + (np.asarray(t, float) + 0.5) / self.state.end * self.box.width()

    def paint(self, p: QPainter, w: float, h: float) -> None:
        s = self.state
        if not s.series:
            return
        self.frame(w, h)
        y = s.smooth["actual"]
        self.low, self.high = 0.0, float(np.nanmax(y)) * 1.05
        t = np.arange(len(y))
        a, b = float(self.x(s.t0 - 0.5)), float(self.x(s.t1 - 0.5))
        p.fillRect(self.box, th.col("window"))
        p.fillRect(QRectF(a, self.box.top(), b - a, self.box.height()), th.col("raise"))
        step = max(1, len(t) // 1400)
        self.band(p, t[::step], np.where(np.isfinite(y), 0.0, np.nan)[::step], y[::step], th.col("actual", 0.5))
        if s.study:
            for c in s.study.changes:
                p.fillRect(QRectF(float(self.x(c["change"])), self.box.top(), 2, self.box.height()), th.col("alarm"))
        p.setPen(QPen(th.col("accent"), 1.5))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(a, self.box.top(), max(3.0, b - a), self.box.height()), 3, 3)

    def to(self, x: float) -> None:
        t = (x - self.left) / max(1.0, self.width() - self.left - self.right) * self.state.end
        half = (self.state.t1 - self.state.t0) / 2
        self.state.look(t - half, t + half)

    def mousePressEvent(self, e) -> None:
        if self.state.series:
            self.to(e.position().x())

    def mouseMoveEvent(self, e) -> None:
        if self.state.series and e.buttons() & Qt.MouseButton.LeftButton:
            self.to(e.position().x())


class Carpet(TimeChart):
    """Seven rows for the weekdays, one column per month. Colour: above or below the average of the week."""

    title = "Weekly rhythm by month"
    left = 100.0
    picked = Signal(str, int)

    def __init__(self, state: State):
        super().__init__(state, 250)
        self.pick = {"a": None, "b": None}
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("Demand of each weekday compared with its week, for every month")

    def paint(self, p: QPainter, w: float, h: float) -> None:
        s = self.state
        if not s.series:
            return
        self.top = 36.0
        self.frame(w, h)
        row = self.box.height() / 7
        for d in range(7):
            text(p, self.box.left() - 14, self.box.top() + row * (d + 0.5) + 4.5, WEEK[d], "soft", 13, align="right")
        p.save()
        p.setClipRect(self.box.adjusted(0, -34, 0, 0))
        for m in s.months:
            if m["end"] < s.t0 or m["at"] > s.t1:
                continue
            a, b = float(self.x(m["at"] - 0.5)), float(self.x(m["end"] - 0.5))
            for d, v in enumerate(m["shape"]):
                cell = QRectF(a, self.box.top() + row * d, b - a - (1 if b - a > 5 else 0), row - 2)
                if v is not None:
                    p.fillRect(cell, th.diverge((v - 1) / 0.5))
                    if b - a > 46:
                        text(p, cell.center().x(), cell.center().y() + 4.5, f"{v * 100 - 100:+.0f}%", "text", 12, align="mid")
        st = s.study
        if st:
            taken = -1e9
            for i, c in enumerate(st.changes):
                x = float(self.x(c["change"] - 0.5))
                p.fillRect(QRectF(x - 1, self.box.top() - 4, 2.5, self.box.height() + 2), th.col("alarm"))
                name = f"Change {i + 1}"
                if x + 6 < taken:
                    name = str(i + 1)
                taken = max(x, taken) + 12 + text(p, max(x, taken) + (0 if x < taken else 6), self.box.top() - 10, name, "alarm", 12.5, 600)
        for name, m in self.pick.items():
            if m is not None and m < len(s.months):
                mm = s.months[m]
                r = QRectF(float(self.x(mm["at"] - 0.5)), self.box.top(), 0, self.box.height() - 2)
                r.setRight(float(self.x(mm["end"] - 0.5)))
                p.setPen(QPen(th.col("text"), 2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(r.adjusted(-1, -1, 1, 1))
                mid = r.left() + 15 if r.width() > 46 else r.center().x()
                pill = QPainterPath()
                pill.addRoundedRect(QRectF(mid - 10, self.box.bottom() - 24, 20, 18), 4, 4)
                p.fillPath(pill, th.col("text"))
                text(p, mid, self.box.bottom() - 10.5, name.upper(), "canvas", 12.5, 700, "mid")
        p.restore()
        self.time_axis(p)
        t = s.hover
        if t is not None and t < len(s.series) and self.box.width() / (s.t1 - s.t0) * 30 <= 46:  # wide cells show their own numbers
            m = self.month_of(t)
            if m is not None:
                mm = s.months[m]
                y, mo = mm["month"].split("-")
                rows = [(None, WEEK[d], "no data" if v is None else f"{v * 100 - 100:+.0f}%") for d, v in enumerate(mm["shape"])]
                card(p, float(self.x(t)), self.box.top() + 8, rows, f"{MONTHS[int(mo) - 1]} {y}", self.box)

    def month_of(self, t: int) -> int | None:
        return next((i for i, m in enumerate(self.state.months) if m["at"] <= t < m["end"]), None)

    def mouseReleaseEvent(self, e) -> None:
        moved = self.drag is not None and abs(self.drag[0] - e.position().x()) > 4
        super().mouseReleaseEvent(e)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        if not moved and self.state.series:
            m = self.month_of(int(self.day_at(e.position().x())))
            if m is not None:
                self.picked.emit("a" if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else "b", m)

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton:
            super().mousePressEvent(e)

    def mouseDoubleClickEvent(self, e) -> None:
        pass


class WeekShape(Chart):
    """Two weekly shapes on top of each other: before as an outline, after as bars."""

    title = "Weekly shape before and after"

    def __init__(self, state: State, height: int = 180, compact: bool = False):
        super().__init__(state, height)
        self.a: np.ndarray | None = None
        self.b: np.ndarray | None = None
        self.names = ("before", "after")
        self.compact = compact

    def set(self, a, b, names=("before", "after")) -> None:
        self.a, self.b = np.array(a, float), np.array(b, float)
        self.names = names
        self.setAccessibleName(
            "; ".join(f"{WEEK[d]}: {names[0]} {self.a[d]:.2f}, {names[1]} {self.b[d]:.2f}" for d in range(7) if np.isfinite(self.a[d]) and np.isfinite(self.b[d]))
        )
        self.update()

    def paint(self, p: QPainter, w: float, h: float) -> None:
        if self.a is None:
            return
        small = self.compact
        left, top, bottom = (6.0, 8.0, 22.0) if small else (54.0, 34.0, 28.0)
        box = QRectF(left, top, w - left - 6, h - top - bottom)
        high = max(1.3, float(np.nanmax(np.concatenate([self.a, self.b, [1.0]])))) * 1.06
        y = lambda v: box.bottom() - v / high * box.height()  # noqa: E731
        if not small:
            for v in (0, 0.5, 1.0, 1.5):
                if v < high:
                    p.setPen(QPen(th.col("line" if v == 1 else "grid"), 1))
                    p.drawLine(QPointF(box.left(), y(v)), QPointF(box.right(), y(v)))
                    text(p, box.left() - 9, y(v) + 4, f"{v * 100:.0f}%", "faint", align="right")
        else:
            p.setPen(QPen(th.col("line"), 1))
            p.drawLine(QPointF(box.left(), y(1)), QPointF(box.right(), y(1)))
        step = box.width() / 7
        for d in range(7):
            x = box.left() + step * d
            width = min(step * 0.62, 64)
            x0 = x + (step - width) / 2
            if np.isfinite(self.b[d]):
                path = QPainterPath()
                path.addRoundedRect(QRectF(x0, y(self.b[d]), width, box.bottom() - y(self.b[d])), 3, 3)
                p.fillPath(path, th.col("weekend" if d > 4 else "week"))
                if not small and step > 46:
                    text(p, x + step / 2, box.bottom() - 9, f"{self.b[d] * 100:.0f}%", "canvas", 12.5, 600, "mid")
            if np.isfinite(self.a[d]):
                p.setPen(QPen(th.col("text"), 2.4 if not small else 2))
                p.drawLine(QPointF(x0 - 5, y(self.a[d])), QPointF(x0 + width + 5, y(self.a[d])))
            text(p, x + step / 2, box.bottom() + 17, DAYS[d] if step > 34 else DAYS[d][0], "soft", 12.5 if not small else 12, align="mid")
        if not small:
            p.setPen(QPen(th.col("text"), 2.4))
            p.drawLine(QPointF(box.left(), 14), QPointF(box.left() + 20, 14))
            x = box.left() + 28 + text(p, box.left() + 28, 18.5, self.names[0], "soft", 13) + 24
            p.fillRect(QRectF(x, 8, 7, 12), th.col("week"))
            p.fillRect(QRectF(x + 9, 8, 7, 12), th.col("weekend"))
            text(p, x + 24, 18.5, f"{self.names[1]} (weekend in colour)", "soft", 13)


class ScoreChart(TimeChart):
    """What the detector saw at every weekly check, and the limit at which it raises the alarm."""

    title, top = "Drift detector", 36.0

    def __init__(self, state: State):
        super().__init__(state, 200)
        self.setAccessibleName("Detector score over time and its alarm limit")

    def paint(self, p: QPainter, w: float, h: float) -> None:
        s, st = self.state, self.state.study
        if not st:
            return
        self.frame(w, h)
        pts = np.array(st.trails["adaptive"].scores, float).reshape(-1, 2)
        seen = pts[(pts[:, 0] >= s.t0 - 30) & (pts[:, 0] <= s.t1 + 30)]
        self.low = 0.0
        self.high = max(st.limit * 1.35, float(seen[:, 1].max()) * 1.08 if len(seen) else 0)
        self.value_axis(p, lambda v: f"{v:g}", 4)
        self.time_axis(p)
        p.save()
        p.setClipRect(self.box.adjusted(-1, -30, 1, 1))
        self.change_marks(p, labels=True)
        if len(seen):
            x, y = self.x(seen[:, 0]), self.y(seen[:, 1])
            line = [QPointF(a, b) for a, b in zip(x, y, strict=True)]
            base = self.box.bottom()
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(th.col("actual", 0.14))
            p.drawPolygon(QPolygonF([QPointF(x[0], base), *line, QPointF(x[-1], base)]))
            p.setPen(QPen(th.col("actual"), 1.7))
            p.drawPolyline(QPolygonF(line))
            p.setPen(QPen(th.col("canvas"), 1.5))
            p.setBrush(th.col("alarm"))
            for a, v in seen:
                if v > st.limit:
                    p.drawEllipse(QPointF(float(self.x(a)), float(self.y(v))), 5.5, 5.5)
        p.restore()
        yl = float(self.y(st.limit))
        p.setPen(QPen(th.col("alarm"), 1.5))
        p.drawLine(QPointF(self.box.left(), yl), QPointF(self.box.right(), yl))
        label = f"Alarm limit {st.limit:g}"
        wl = width_of(label, 12.5, 600)
        p.fillRect(QRectF(self.box.left() + 6, yl - 20, wl + 8, 17), th.col("canvas", 0.85))
        text(p, self.box.left() + 10, yl - 7, label, "alarm", 12.5, 600)
        x = self.pointer(p)
        if x is not None and len(pts):
            i = int(np.abs(pts[:, 0] - s.hover).argmin())
            if abs(pts[i, 0] - s.hover) <= 31:
                card(p, x, self.box.top() + 6, [(None, DETECTORS[st.plan.detector], f"{pts[i, 1]:.2f}"), (None, "Limit", f"{st.limit:g}")], f"Check on {nice_day(s.date(int(pts[i, 0])))}", self.box)


class ErrorChart(TimeChart):
    """The error of every strategy over time, as an average of half a year."""

    title = "Error over time"

    def __init__(self, state: State):
        super().__init__(state, 220)
        self.setAccessibleName("Forecast error of each strategy, averaged over the past 26 weeks")
        self.cache: dict = {}
        state.studied.connect(self.cache.clear)
        state.opened.connect(self.cache.clear)

    def curves(self) -> dict:
        st = self.state.study
        if not self.cache:
            y = st.series.y
            for k in POLICIES:
                e = np.abs(np.expm1(st.trails[k].p) - y)
                ok = np.isfinite(e)
                num, den, n = (np.concatenate([[0], np.cumsum(np.where(ok, v, 0))]) for v in (e, y, np.ones(len(y))))
                t = np.arange(len(y))
                a = np.maximum(t - 181, 0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    v = (num[t + 1] - num[a]) / (den[t + 1] - den[a])
                v[(n[t + 1] - n[a]) < 56] = np.nan
                self.cache[k] = v
        return self.cache

    def paint(self, p: QPainter, w: float, h: float) -> None:
        s, st = self.state, self.state.study
        if not st:
            return
        self.right = 124.0
        self.frame(w, h)
        a, b = self.slice()
        t = np.arange(a, b)
        c = self.curves()
        live = [k for k in POLICIES if s.visible[k]]
        v = np.concatenate([c[k][a:b] for k in live]) if live else np.array([np.nan])
        v = v[np.isfinite(v)]
        if not len(v):
            self.empty(p, w, h, "No forecasts in this period. Move to later days, or show a strategy.")
            return
        pad = (v.max() - v.min()) * 0.12 + 0.002
        self.low, self.high = max(0.0, float(v.min() - pad)), float(v.max() + pad)
        self.value_axis(p, lambda q: f"{q * 100:g}%")
        self.time_axis(p)
        p.save()
        p.setClipRect(self.box.adjusted(-1, -1, 1, 1))
        self.change_marks(p)
        ends = []
        for k in live:
            self.line(p, t, c[k][a:b], pen_of(k, 2.2))
            good = np.flatnonzero(np.isfinite(c[k][a:b]) & (t <= s.t1))
            if len(good):
                ends.append([float(self.y(c[k][a + good[-1]])), k])
        p.restore()
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 17)
        over = max(0.0, ends[-1][0] - self.box.bottom()) if ends else 0
        for y, k in ends:
            p.setPen(pen_of(k, 3))
            p.drawLine(QPointF(self.box.right() + 8, y - over), QPointF(self.box.right() + 22, y - over))
            text(p, self.box.right() + 28, y - over + 4.5, POLICIES[k], "text", 13)
        x = self.pointer(p)
        if x is not None and s.hover < len(s.series):
            rows = [(k, POLICIES[k], f"{c[k][s.hover] * 100:.1f}%") for k in live if np.isfinite(c[k][s.hover])]
            if rows:
                card(p, x, self.box.top() + 6, rows, f"Half a year up to {nice_day(s.date(s.hover))}", self.box)


class Gains(Chart):
    """How much smaller one strategy's error is than another's, with the range that luck allows."""

    title = "Is the difference real"

    def __init__(self, state: State):
        super().__init__(state, 190)
        self.setAccessibleName("Gains between strategies with 95 percent ranges")

    def paint(self, p: QPainter, w: float, h: float) -> None:
        st = self.state.study
        if not st:
            return
        rows = [(f"{POLICIES[t['a']]} instead of {POLICIES[t['b']].lower()}", t, st.table[t["b"]]["mae"]) for t in st.tests]
        tight = w < 480  # names above the lines instead of beside them
        left, right = (8.0 if tight else 232.0), 104.0
        span = [v / m for _, t, m in rows for v in (t["low"], t["high"])] + [0.0]
        low, high = min(span), max(span)
        pad = (high - low) * 0.08 + 0.004
        low, high = low - pad, high + pad
        x = lambda v: left + (v - low) / (high - low) * (w - left - right)  # noqa: E731
        step = (h - 40) / len(rows)
        p.setPen(QPen(th.col("faint"), 1.2))
        if not tight:
            p.drawLine(QPointF(x(0), 4), QPointF(x(0), h - 30))
        text(p, x(0), h - 12, "no difference", "faint", align="mid")
        if x(high) - x(0) > 150:
            text(p, x(high), h - 12, "smaller error", "faint", align="right")
        for i, (name, t, m) in enumerate(rows):
            y = 6 + step * (i + 0.5)
            sure = t["p_holm"] < 0.05
            tone = "soft" if not sure else "accent" if t["gain"] > 0 else "alarm"
            text(p, 0, y - 6 if tight else y + 4.5, name, "text", 13.5)
            y += 8 if tight else 0
            if tight:
                p.setPen(QPen(th.col("faint"), 1.2))
                p.drawLine(QPointF(x(0), y - 7), QPointF(x(0), y + 7))
            p.setPen(QPen(th.col(tone), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(x(t["low"] / m), y), QPointF(x(t["high"] / m), y))
            p.setPen(QPen(th.col("canvas"), 2))
            p.setBrush(th.col(tone))
            p.drawEllipse(QPointF(x(t["share"]), y), 6.5, 6.5)
            y -= 8 if tight else 0
            text(p, w - 4, y - 2, f"{t['share'] * 100:+.1f}%", "text", 13.5, 600, "right")
            text(p, w - 4, y + 14, "real" if sure else "could be luck", "soft", 12, align="right")


class Ahead(Chart):
    """The days to come as bars with their range, after the last weeks that are known."""

    title = "Forecast"

    def __init__(self, state: State):
        super().__init__(state, 250)
        self.hit: int | None = None
        self.setAccessibleName("Forecast for the next days with 80 percent ranges")

    def paint(self, p: QPainter, w: float, h: float) -> None:
        s, st = self.state, self.state.study
        if not st or not st.ahead["days"]:
            if st:
                text(p, w / 2, h / 2, "No forecast: the last four weeks have too many missing days.", "soft", 14, align="mid")
            return
        k = len(st.ahead["days"])
        past = 28 if k <= 14 else 42
        n = len(s.series)
        y = np.concatenate([s.series.y[n - past :], st.ahead["mid"]])
        top = float(max(np.nanmax(y), max(st.ahead["high"]))) * 1.08
        box = QRectF(62, 16, w - 62 - 12, h - 16 - 50)
        from .plot import ticks

        yy = lambda v: box.bottom() - v / top * box.height()  # noqa: E731
        for v in ticks(0, top):
            p.setPen(QPen(th.col("line" if v == 0 else "grid"), 1))
            p.drawLine(QPointF(box.left(), yy(v)), QPointF(box.right(), yy(v)))
            text(p, box.left() - 10, yy(v) + 4, short(v), "faint", align="right")
        step = box.width() / len(y)
        self.geo = (box.left(), step, past, n)
        edge = box.left() + step * past
        p.fillRect(QRectF(edge, box.top() - 8, box.right() - edge, box.height() + 8), th.col(st.advice, 0.08))
        for i, v in enumerate(y):
            x = box.left() + step * i
            width = min(step * 0.7, 46)
            x0 = x + (step - width) / 2
            d = s.date(n - past + i)
            wd = (int(d.astype(int)) + 3) % 7
            if np.isfinite(v):
                path = QPainterPath()
                path.addRoundedRect(QRectF(x0, yy(v), width, box.bottom() - yy(v)), min(4, width / 3), min(4, width / 3))
                p.fillPath(path, th.col(st.advice) if i >= past else th.col("week", 0.55 if wd < 5 else 0.3))
            if i >= past:
                a, b = st.ahead["low"][i - past], st.ahead["high"][i - past]
                c = x + step / 2
                p.setPen(QPen(th.col("text"), 1.6))
                p.drawLine(QPointF(c, yy(a)), QPointF(c, yy(b)))
                for q in (a, b):
                    p.drawLine(QPointF(c - 4, yy(q)), QPointF(c + 4, yy(q)))
            tall = step > 26
            if tall or wd == 0 or (i >= past and step > 12):
                text(p, x + step / 2, box.bottom() + 18, DAYS[wd] if step > 30 else DAYS[wd][0], "soft" if i >= past else "faint", 12.5, align="mid")
            if wd == 0:
                text(p, x + step / 2, box.bottom() + 36, nice_day(d, False), "soft", 12.5, align="mid")
        if self.hit is not None and self.hit < len(y):
            i = self.hit
            d = s.date(n - past + i)
            rows = [("actual", "Real", f"{y[i]:,.0f}" if np.isfinite(y[i]) else "missing")]
            if i >= past:
                rows = [(st.advice, "Forecast", f"{y[i]:,.0f}"), (None, "80% range", f"{st.ahead['low'][i - past]:,.0f} to {st.ahead['high'][i - past]:,.0f}")]
            card(p, box.left() + step * (i + 0.5), box.top() + 4, rows, f"{DAYS[(int(d.astype(int)) + 3) % 7]} {nice_day(d)}", box)

    def mouseMoveEvent(self, e) -> None:
        if hasattr(self, "geo"):
            i = int((e.position().x() - self.geo[0]) // self.geo[1])
            self.hit = i if i >= 0 else None
            self.update()

    def leaveEvent(self, _) -> None:
        self.hit = None
        self.update()


class Film(Chart):
    """Every month as one small frame that shows the shape of its week. Click a frame to go there."""

    title = "Filmstrip"
    STEP, HEIGHT = 62, 104

    def __init__(self, state: State):
        super().__init__(state, self.HEIGHT)
        self.setFixedHeight(self.HEIGHT)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("All months as small weekly shapes")
        state.ranged.connect(self.update)
        state.hovered.connect(self.update)
        state.opened.connect(self.fit)
        self.anchor: int | None = None

    def fit(self) -> None:
        self.setFixedWidth(max(10, len(self.state.months) * self.STEP + 12))

    def sizeHint(self) -> QSize:
        return QSize(max(10, len(self.state.months) * self.STEP + 12), self.HEIGHT)

    def paint(self, p: QPainter, w: float, h: float) -> None:
        s = self.state
        changes = {}
        if s.study:
            for i, c in enumerate(s.study.changes):
                m = next((k for k, x in enumerate(s.months) if x["at"] <= c["change"] < x["end"]), None)
                if m is not None:
                    changes[m] = i + 1
        clip = self.visibleRegion().boundingRect() if self.isVisible() else None
        for i, m in enumerate(s.months):
            x = 6 + i * self.STEP
            if clip is not None and (x > clip.right() + self.STEP or x + self.STEP < clip.left()):
                continue
            inside = m["end"] > s.t0 + 0.5 and m["at"] < s.t1 - 0.5
            here = s.hover is not None and m["at"] <= s.hover < m["end"]
            frame = QRectF(x + 2, 8, self.STEP - 4, 62)
            path = QPainterPath()
            path.addRoundedRect(frame, 5, 5)
            p.fillPath(path, th.col("canvas" if inside else "panel"))
            if here or i in changes:
                p.setPen(QPen(th.col("text" if here else "alarm"), 1.6))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(path)
            base, high = frame.bottom() - 7, 46
            for d, v in enumerate(m["shape"]):
                if v is not None:
                    bh = min(v / 1.6, 1) * high
                    bar = QPainterPath()
                    bar.addRoundedRect(QRectF(frame.left() + 7 + d * 6.5, base - bh, 4.6, bh), 1.6, 1.6)
                    p.fillPath(bar, th.col("weekend" if d > 4 else "week", 1 if inside else 0.45))
            year, mo = m["month"].split("-")
            jan = mo == "01" or i == 0
            text(p, x + self.STEP / 2, 88, year if jan else MONTHS[int(mo) - 1], "text" if jan else "soft" if inside else "faint", 12.5, 600 if jan else 400, "mid")
            if i in changes:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(th.col("alarm"))
                p.drawEllipse(QPointF(frame.right() - 2, 11), 8.5, 8.5)
                text(p, frame.right() - 2, 15.5, str(changes[i]), "canvas", 12, 700, "mid")

    def at(self, x: float) -> int | None:
        i = int((x - 6) // self.STEP)
        return i if 0 <= i < len(self.state.months) else None

    def mousePressEvent(self, e) -> None:
        i = self.at(e.position().x())
        if i is None or e.button() != Qt.MouseButton.LeftButton:
            return
        first = self.anchor if e.modifiers() & Qt.KeyboardModifier.ShiftModifier and self.anchor is not None else i
        if first == i:
            self.anchor = i
        a, b = sorted((first, i))
        m = self.state.months
        pad = 15 if a == b else 0
        self.state.look(m[a]["at"] - pad, m[b]["end"] + pad)

    def mouseMoveEvent(self, e) -> None:
        i = self.at(e.position().x())
        self.state.point(None if i is None else (self.state.months[i]["at"] + self.state.months[i]["end"]) // 2)

    def leaveEvent(self, _) -> None:
        self.state.point(None)

    def keyPressEvent(self, e) -> None:
        step = {Qt.Key.Key_Left: -1, Qt.Key.Key_Right: 1}.get(e.key())
        if step is None or not self.state.months:
            super().keyPressEvent(e)
            return
        i = min(max((self.anchor if self.anchor is not None else -1) + step, 0), len(self.state.months) - 1)
        self.anchor = i
        m = self.state.months[i]
        self.state.look(m["at"] - 15, m["end"] + 15)


class Thumb(Chart):
    """A small silent line, for the start window and the import preview."""

    title = "Preview"

    def __init__(self, state: State, height: int = 74):
        super().__init__(state, height)
        self.v: np.ndarray | None = None
        self.marks: list[float] = []
        self.setMouseTracking(False)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def set(self, v: np.ndarray | None, marks: list[float] = ()) -> None:
        self.v, self.marks = v, list(marks)
        self.update()

    def paint(self, p: QPainter, w: float, h: float) -> None:
        if self.v is None or not np.isfinite(self.v).any():
            return
        step = max(1, math.ceil(len(self.v) / max(40, w)))
        v = self.v[::step]
        top = float(np.nanquantile(v, 0.99)) * 1.15 or 1.0
        v = np.minimum(v, top)
        x = np.linspace(1, w - 1, len(v))
        for m in self.marks:
            p.fillRect(QRectF(m * w, 0, 2, h), th.col("alarm"))
        ok = np.isfinite(v)
        pts = [QPointF(a, h - 2 - b / top * (h - 6)) for a, b in zip(x[ok], v[ok], strict=True)]
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(th.col("actual", 0.13))
        p.drawPolygon(QPolygonF([QPointF(pts[0].x(), h), *pts, QPointF(pts[-1].x(), h)]))
        p.setPen(QPen(th.col("actual"), 1.4))
        p.drawPolyline(QPolygonF(pts))

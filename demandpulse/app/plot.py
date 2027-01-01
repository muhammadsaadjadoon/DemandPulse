"""The chart base: axes, zoom, drag, one shared pointer, and saving as a picture."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QFileDialog, QMenu, QWidget

from . import theme as th
from .state import MONTHS, State, nice_day, short


def ticks(low: float, high: float, count: int = 5) -> list[float]:
    span = high - low
    if not np.isfinite(span) or span <= 0:
        return []
    step = 10 ** math.floor(math.log10(span / count))
    step *= next(m for m in (1, 2, 2.5, 5, 10) if span / (step * m) <= count)
    first = math.ceil(low / step - 1e-9) * step
    return [first + i * step for i in range(int((high - first) / step + 1e-9) + 1)]


def text(p: QPainter, x: float, y: float, s: str, colour: str = "soft", size: float = 12.5, weight: int = 400, align: str = "left") -> float:
    """Draws one line with its baseline at y. Returns the width."""
    p.setFont(th.font(size, weight))
    p.setPen(th.col(colour))
    w = p.fontMetrics().horizontalAdvance(s)
    p.drawText(QPointF(x - (w if align == "right" else w / 2 if align == "mid" else 0), y), s)
    return w


def width_of(s: str, size: float = 12.5, weight: int = 400) -> float:
    from PySide6.QtGui import QFontMetricsF

    return QFontMetricsF(th.font(size, weight)).horizontalAdvance(s)


class Chart(QWidget):
    """Anything that is painted and can be copied as a picture."""

    title = "Chart"

    def __init__(self, state: State, height: int = 200):
        super().__init__()
        self.state = state
        self.setMinimumHeight(height)
        self.setMouseTracking(True)
        for s in (state.studied, state.opened, state.shown, state.themed):
            s.connect(self.update)

    def paintEvent(self, _) -> None:
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        self.paint(p, self.width(), self.height())
        p.end()

    def paint(self, p: QPainter, w: float, h: float) -> None:
        raise NotImplementedError

    def picture(self, w: int, h: int, scale: float = 2.0) -> QImage:
        im = QImage(round(w * scale), round(h * scale), QImage.Format.Format_ARGB32_Premultiplied)
        im.setDevicePixelRatio(scale)
        im.fill(th.col("canvas"))
        p = QPainter(im)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        self.paint(p, w, h)
        p.end()
        return im

    def contextMenuEvent(self, e) -> None:
        m = QMenu(self)
        m.addAction(th.icon("copy"), "Copy picture", lambda: QGuiApplication.clipboard().setImage(self.picture(self.width(), self.height())))
        m.addAction(th.icon("image"), "Save picture…", self.save_picture)
        m.exec(e.globalPos())

    def save_picture(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save picture", f"{self.title}.png", "PNG picture (*.png)")
        if path:
            self.picture(self.width(), self.height(), 3).save(path if path.lower().endswith(".png") else path + ".png")


class TimeChart(Chart):
    """A chart with days on the horizontal axis. All of them share the same range and the same pointer."""

    left, right, top, bottom = 62.0, 18.0, 14.0, 28.0

    def __init__(self, state: State, height: int = 200):
        super().__init__(state, height)
        self.drag: tuple[float, float, float] | None = None
        state.ranged.connect(self.update)
        state.hovered.connect(self.update)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolTipDuration(0)

    # -- geometry
    def frame(self, w: float, h: float) -> None:
        self.box = QRectF(self.left, self.top, max(10.0, w - self.left - self.right), max(10.0, h - self.top - self.bottom))

    def x(self, t):
        return self.box.left() + (np.asarray(t, float) - self.state.t0 + 0.5) / (self.state.t1 - self.state.t0) * self.box.width()

    def day_at(self, x: float) -> float:
        return self.state.t0 + (x - self.left) / max(1.0, self.width() - self.left - self.right) * (self.state.t1 - self.state.t0)

    def y(self, v):
        a, b = self.low, self.high
        return self.box.bottom() - (np.asarray(v, float) - a) / (b - a) * self.box.height()

    def slice(self) -> tuple[int, int]:
        n = len(self.state.series)
        return max(0, int(self.state.t0) - 1), min(n, int(math.ceil(self.state.t1)) + 1)

    # -- drawing helpers
    def line(self, p: QPainter, t: np.ndarray, v: np.ndarray, pen: QPen) -> None:
        ok = np.isfinite(v)
        if not ok.any():
            return
        px, py = self.x(t), self.y(v)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(np.int8), [0]])))
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for a, b in zip(edges[::2], edges[1::2], strict=True):
            if b - a == 1:
                p.drawPoint(QPointF(px[a], py[a]))
            else:
                p.drawPolyline(QPolygonF([QPointF(x, y) for x, y in zip(px[a:b], py[a:b], strict=True)]))

    def band(self, p: QPainter, t: np.ndarray, low: np.ndarray, high: np.ndarray, fill) -> None:
        ok = np.isfinite(low) & np.isfinite(high)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(np.int8), [0]])))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(fill)
        px, a_, b_ = self.x(t), self.y(low), self.y(high)
        for a, b in zip(edges[::2], edges[1::2], strict=True):
            up = [QPointF(x, y) for x, y in zip(px[a:b], b_[a:b], strict=True)]
            down = [QPointF(x, y) for x, y in zip(px[a:b][::-1], a_[a:b][::-1], strict=True)]
            p.drawPolygon(QPolygonF(up + down))

    def value_axis(self, p: QPainter, fmt=short, count: int = 5) -> None:
        for v in ticks(self.low, self.high, count):
            y = float(self.y(v))
            p.setPen(QPen(th.col("grid" if v else "line"), 1))
            p.drawLine(QPointF(self.box.left(), y), QPointF(self.box.right(), y))
            text(p, self.box.left() - 10, y + 4, fmt(v), "faint", align="right")

    def time_axis(self, p: QPainter) -> None:
        s, span = self.state, self.state.t1 - self.state.t0
        per = self.box.width() / span
        first, last = self.state.date(math.floor(s.t0)), self.state.date(math.ceil(s.t1))
        marks: list[tuple[np.datetime64, str]] = []
        if per * 365 < 620:
            step = 1 if per * 365 > 46 else 2 if per * 365 > 23 else 5
            for y in np.arange(first.astype("datetime64[Y]"), last.astype("datetime64[Y]") + np.timedelta64(1, "Y")):
                if int(str(y)) % step == 0:
                    marks.append((y, str(y)))
        elif per * 30 > 260:
            days = np.arange(first, last + np.timedelta64(1, "D"))
            step = 7 if per < 46 else 1
            days = days[(days.astype(int) + 3) % step == 0]
            marks = [(d, nice_day(d, False)) for d in days]
        else:
            step = next(k for k in (1, 2, 3, 6) if per * 30.4 * k > 62)
            for m in np.arange(first.astype("datetime64[M]"), last.astype("datetime64[M]") + np.timedelta64(1, "M")):
                i = int(str(m)[5:7]) - 1
                if i % step == 0:
                    marks.append((m, str(m)[:4] if i == 0 else MONTHS[i]))
        start = self.state.series.days[0]
        for d, label in marks:
            x = float(self.x((d.astype("datetime64[D]") - start).astype(int) - 0.5))
            if self.box.left() - 1 <= x <= self.box.right() + 1:
                p.setPen(QPen(th.col("line"), 1))
                p.drawLine(QPointF(x, self.box.bottom()), QPointF(x, self.box.bottom() + 5))
                strong = len(label) == 4 and label.isdigit()
                half = width_of(label, 12.5, 600 if strong else 400) / 2
                if x + half < self.box.right() + self.right and x - half > 4:
                    text(p, x, self.box.bottom() + 20, label, "soft" if strong else "faint", weight=600 if strong else 400, align="mid")

    def pointer(self, p: QPainter) -> float | None:
        """The shared vertical line. Returns its x, when it is inside."""
        t = self.state.hover
        if t is None or not self.state.t0 - 0.5 <= t <= self.state.t1:
            return None
        x = float(self.x(t))
        p.setPen(QPen(th.col("faint"), 1))
        p.drawLine(QPointF(x, self.box.top()), QPointF(x, self.box.bottom()))
        return x

    def change_marks(self, p: QPainter, labels: bool = False) -> None:
        st = self.state.study
        if not st:
            return
        taken = -1e9
        for i, c in enumerate(st.changes):
            a, b = float(self.x(c["change"] - 0.5)), float(self.x(c["at"] - 0.5))
            if b < self.box.left() or a > self.box.right():
                continue
            left = max(a, self.box.left())
            p.fillRect(QRectF(left, self.box.top(), max(1.0, min(b, self.box.right()) - left), self.box.height()), th.col("alarm", 0.16))
            if a >= self.box.left():
                p.setPen(QPen(th.col("alarm"), 1.5))
                p.drawLine(QPointF(a, self.box.top()), QPointF(a, self.box.bottom()))
            if labels:
                s = f"Change {i + 1}"
                w = width_of(s, 12.5, 600) + 16
                x = min(left, self.box.right() - w)
                if x < taken + 4:
                    s, w = str(i + 1), width_of(str(i + 1), 12.5, 600) + 14
                    x = max(left, taken + 3)
                flag = QPainterPath()
                flag.addRoundedRect(QRectF(x, self.box.top() - 24, w, 21), 4, 4)
                p.fillPath(flag, th.col("alarm"))
                text(p, x + w / 2, self.box.top() - 9, s, "canvas", 12.5, 600, "mid")
                taken = x + w

    def empty(self, p: QPainter, w: float, h: float, s: str) -> None:
        text(p, w / 2, h / 2, s, "faint", 14, align="mid")

    # -- pointer, zoom, drag
    def mouseMoveEvent(self, e) -> None:
        if not self.state.series:
            return
        x = e.position().x()
        if self.drag:
            start, a, b = self.drag
            shift = (start - x) / max(1.0, self.width() - self.left - self.right) * (b - a)
            self.state.look(a + shift, b + shift)
        elif self.left <= x <= self.width() - self.right:
            self.state.point(int(math.floor(self.day_at(x))))
        else:
            self.state.point(None)

    def leaveEvent(self, _) -> None:
        self.state.point(None)

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton and self.state.series:
            self.drag = (e.position().x(), self.state.t0, self.state.t1)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseReleaseEvent(self, _) -> None:
        self.drag = None
        self.unsetCursor()

    def mouseDoubleClickEvent(self, _) -> None:
        if self.state.series:
            self.state.look(0, self.state.end)

    def wheelEvent(self, e) -> None:
        if not self.state.series:
            return
        d = e.angleDelta()
        a, b = self.state.t0, self.state.t1
        if abs(d.x()) > abs(d.y()):
            shift = -d.x() / 1200 * (b - a)
            self.state.look(a + shift, b + shift)
        else:
            self.zoom(0.82 ** (d.y() / 120), self.day_at(e.position().x()))
        e.accept()

    def zoom(self, factor: float, around: float | None = None) -> None:
        a, b = self.state.t0, self.state.t1
        t = (a + b) / 2 if around is None else min(max(around, a), b)
        width = min(max((b - a) * factor, 21), self.state.end)
        share = (t - a) / (b - a)
        self.state.look(t - share * width, t + (1 - share) * width)

    def keyPressEvent(self, e) -> None:
        if not self.state.series:
            return
        a, b = self.state.t0, self.state.t1
        step = (b - a) * 0.15
        k = e.key()
        if k == Qt.Key.Key_Left:
            self.state.look(a - step, b - step)
        elif k == Qt.Key.Key_Right:
            self.state.look(a + step, b + step)
        elif k in (Qt.Key.Key_Plus, Qt.Key.Key_Equal, Qt.Key.Key_Up):
            self.zoom(0.75)
        elif k in (Qt.Key.Key_Minus, Qt.Key.Key_Down):
            self.zoom(1.33)
        elif k == Qt.Key.Key_Home:
            self.state.look(0, self.state.end)
        else:
            super().keyPressEvent(e)

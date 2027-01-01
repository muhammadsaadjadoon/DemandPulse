"""Small widgets that several parts of the window share."""

from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import QAbstractButton, QButtonGroup, QFrame, QHBoxLayout, QLabel, QLayout, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from . import theme as th
from .charts import pen_of
from .plot import text


def label(s: str = "", kind: str = "", wrap: bool = False) -> QLabel:
    w = QLabel(s)
    if kind:
        w.setProperty("kind", kind)
    w.setWordWrap(wrap)
    if wrap:
        w.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
    return w


def rule() -> QFrame:
    f = QFrame()
    f.setProperty("kind", "rule")
    f.setFixedHeight(1)
    return f


def row(*items, gap: int = 8) -> QHBoxLayout:
    return _fill(QHBoxLayout(), items, gap)


def column(*items, gap: int = 8) -> QVBoxLayout:
    return _fill(QVBoxLayout(), items, gap)


def _fill(box, items, gap):
    box.setContentsMargins(0, 0, 0, 0)
    box.setSpacing(gap)
    for i in items:
        if i is None:
            box.addStretch(1)
        elif isinstance(i, int):
            box.addSpacing(i)
        elif isinstance(i, QLayout):
            box.addLayout(i)
        else:
            box.addWidget(i)
    return box


def hold(layout: QLayout) -> QWidget:
    w = QWidget()
    w.setLayout(layout)
    return w


def button(s: str, icon: str = "", main: bool = False) -> QPushButton:
    b = QPushButton(s)
    if main:
        b.setProperty("kind", "main")
    if icon:
        b.setIcon(th.icon(icon, "on_accent" if main else "soft"))
        b.setProperty("glyph", icon)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


class Segments(QFrame):
    """A few choices side by side, of which one is active."""

    picked = Signal(object)

    def __init__(self, options: list[tuple[object, str]], name: str):
        super().__init__()
        self.setObjectName("seg")
        box = QHBoxLayout(self)
        box.setContentsMargins(1, 1, 1, 1)
        box.setSpacing(0)
        self.group = QButtonGroup(self)
        self.values = [v for v, _ in options]
        for i, (_, s) in enumerate(options):
            b = QPushButton(s)
            b.setCheckable(True)
            b.setAccessibleName(f"{name}: {s}")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            self.group.addButton(b, i)
            box.addWidget(b, 1)
        self.group.idClicked.connect(lambda i: self.picked.emit(self.values[i]))

    def set(self, value) -> None:
        if value in self.values:
            self.group.button(self.values.index(value)).setChecked(True)


class StrategyRow(QAbstractButton):
    """One strategy: its line, its error and its number of trainings. Click to show or hide it in the charts."""

    def __init__(self, key: str, title: str):
        super().__init__()
        self.key, self.title = key, title
        self.error, self.trained, self.best = "", "", False
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(36)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)

    def sizeHint(self) -> QSize:
        return QSize(260, 36)

    def set(self, error: str, trained: str, best: bool) -> None:
        self.error, self.trained, self.best = error, trained, best
        self.setAccessibleName(f"{self.title}, error {error}, trained {trained} times")
        self.update()

    def paintEvent(self, _) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h, on = self.width(), self.height(), self.isChecked()
        if self.underMouse() or self.hasFocus():
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(th.col("raise"))
            p.drawRoundedRect(QRectF(0, 1, w, h - 2), 6, 6)
        box = QRectF(8, h / 2 - 8, 16, 16)
        p.setPen(QPen(th.col(self.key if on else "faint"), 1.5))
        p.setBrush(th.col(self.key) if on else Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(box, 4, 4)
        if on:
            p.setPen(QPen(th.col("canvas"), 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(box.left() + 4, h / 2, box.left() + 7, h / 2 + 3)
            p.drawLine(box.left() + 7, h / 2 + 3, box.left() + 12, h / 2 - 3.5)
        p.setPen(pen_of(self.key, 2.6))
        p.drawLine(34, round(h / 2), 54, round(h / 2))
        text(p, 64, h / 2 + 5, self.title, "text" if on else "soft", 14, 700 if self.best else 500)
        text(p, w - 62, h / 2 + 5, self.error, "text" if on else "soft", 14, 700 if self.best else 400, "right")
        text(p, w - 10, h / 2 + 5, self.trained, "soft", 14, align="right")

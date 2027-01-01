"""The first thing to see: open a file, continue a recent one, or try one of three series."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRectF, Qt, QThread, Signal
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import QAbstractButton, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from ..samples import SAMPLES, load
from . import theme as th
from .bits import button, column, hold, label
from .charts import Thumb
from .state import State, centred

FACTS = {"bridge": "14 years, daily", "complaints": "9 years, daily", "invented": "6 years, daily"}


class _Load(QThread):
    got = Signal(str, object)

    def run(self) -> None:
        for s in SAMPLES:
            self.got.emit(s.id, load(s.id))


class SampleCard(QAbstractButton):
    def __init__(self, state: State, sample):
        super().__init__()
        self.sample = sample
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName(f"Open {sample.title}")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.thumb = Thumb(state, 118)
        name = label(sample.title, "h2")
        text = label(sample.text, "soft", True)
        source = label(f"{FACTS[sample.id]}. {sample.source}.", "small", True)
        for w in (name, text, source):
            w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        left = hold(column(name, text, source, None, gap=5))
        left.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        box = QHBoxLayout(self)
        box.setContentsMargins(20, 17, 20, 15)
        box.setSpacing(26)
        box.addWidget(left, 5)
        box.addWidget(self.thumb, 6, Qt.AlignmentFlag.AlignVCenter)
        self.setMinimumHeight(164)

    def paintEvent(self, _) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        on = self.underMouse() or self.hasFocus()
        p.setBrush(th.col("panel"))
        p.setPen(QPen(th.col("accent" if on else "line"), 1.6 if on else 1))
        p.drawRoundedRect(QRectF(1, 1, self.width() - 2, self.height() - 2), 9, 9)


class Start(QWidget):
    sample = Signal(str)
    browse = Signal()
    recent = Signal(str)

    def __init__(self, state: State):
        super().__init__()
        self.state = state
        self.mark = QLabel()
        self.mark.setPixmap(th.logo(92))
        name = label("DemandPulse")
        name.setStyleSheet("font-size: 42px; font-weight: 800;")
        lead = label("Forecasts that notice when the week itself changes.", "soft", True)
        lead.setStyleSheet("font-size: 17px;")
        self.open = button("Open a file…", "folder-open", main=True)
        self.open.setMinimumHeight(44)
        self.open.clicked.connect(self.browse)
        hint = label("CSV, TSV or Excel with one date column. You can also drop a file anywhere on this window.", "small", True)
        self.list = QListWidget()
        self.list.setProperty("kind", "bare")
        self.list.setAccessibleName("Recent files")
        self.list.setStyleSheet("background: transparent;")
        self.list.itemActivated.connect(lambda i: self.recent.emit(i.data(Qt.ItemDataRole.UserRole)))
        self.list.itemClicked.connect(lambda i: self.recent.emit(i.data(Qt.ItemDataRole.UserRole)))
        self.recent_head = label("Recent", "h3")
        left = QWidget()
        left.setFixedWidth(392)
        box = column(None, self.mark, 10, name, lead, 20, self.open, hint, 22, self.recent_head, self.list, None, gap=8)
        box.setContentsMargins(44, 30, 30, 30)
        left.setLayout(box)
        left.setObjectName("startleft")
        self.cards = {s.id: SampleCard(state, s) for s in SAMPLES}
        for k, c in self.cards.items():
            c.clicked.connect(lambda _=False, k=k: self.sample.emit(k))
        right = QWidget()
        rbox = QVBoxLayout(right)
        rbox.setContentsMargins(40, 30, 52, 30)
        rbox.setSpacing(14)
        rbox.addStretch(1)
        rbox.addWidget(label("Or start with a series that is ready", "h2"))
        rbox.addSpacing(4)
        for c in self.cards.values():
            rbox.addWidget(c)
        rbox.addStretch(1)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(left)
        outer.addWidget(right, 1)
        self.loader = _Load()
        self.loader.got.connect(self._got)
        self.loader.start()

    def _got(self, key: str, s) -> None:
        self.cards[key].thumb.set(centred(s.y, 7))

    def refresh(self, files: list[str]) -> None:
        self.list.clear()
        for f in files:
            i = QListWidgetItem(Path(f).name)
            i.setToolTip(f)
            i.setData(Qt.ItemDataRole.UserRole, f)
            self.list.addItem(i)
        self.list.setVisible(bool(files))
        self.recent_head.setVisible(bool(files))
        self.list.setFixedHeight(min(5, max(1, len(files))) * 34 + 6)

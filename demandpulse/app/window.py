"""The main window: menus, workspaces, inspector, filmstrip and status line."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..engine.data import DataError, Series, read_table
from ..engine.study import suggest
from ..engine.walk import POLICIES, Plan
from ..samples import SAMPLES, load
from . import theme as th
from .bits import column, label, row
from .charts import Film
from .files import export_csv, export_pdf, open_study, save_study
from .importer import Importer
from .inspector import HELP, Inspector
from .jobs import Jobs
from .plot import TimeChart
from .start import Start
from .state import State, nice_day
from .views import ChangesView, ForecastView, RhythmView, SeriesView, StrategiesView

MODES = ("Series", "Rhythm", "Changes", "Strategies", "Forecast")
KINDS = "Data and studies (*.csv *.tsv *.txt *.xlsx *.xlsm *.csv.gz *.dpulse);;All files (*)"


class Commands(QDialog):
    """Ctrl+K: type a few letters to find any command."""

    def __init__(self, window: Window):
        super().__init__(window)
        self.setWindowTitle("Find a command")
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint)
        self.resize(560, 400)
        self.field = QLineEdit()
        self.field.setPlaceholderText("Find a command")
        self.field.setMinimumHeight(44)
        self.list = QListWidget()
        self.list.setAccessibleName("Commands")
        box = QVBoxLayout(self)
        box.setContentsMargins(14, 14, 14, 14)
        box.addWidget(self.field)
        box.addWidget(self.list)
        self.acts = [a for a in window.commands if a.isEnabled() and a.isVisible()]
        self.field.textChanged.connect(self.find)
        self.field.returnPressed.connect(self.go)
        self.list.itemActivated.connect(lambda _: self.go())
        self.list.itemClicked.connect(lambda _: self.go())
        self.find("")
        self.setStyleSheet(f"Commands {{ border: 1px solid {th.col('faint').name()}; }}")

    def find(self, s: str) -> None:
        self.list.clear()
        words = s.lower().split()
        for a in self.acts:
            name = a.text().replace("&", "").rstrip("…")
            if all(w in name.lower() for w in words):
                key = a.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
                i = QListWidgetItem(name + (f"    {key}" if key else ""))
                i.setData(Qt.ItemDataRole.UserRole, a)
                self.list.addItem(i)
        self.list.setCurrentRow(0)

    def keyPressEvent(self, e) -> None:
        if e.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up):
            n = self.list.count()
            if n:
                self.list.setCurrentRow((self.list.currentRow() + (1 if e.key() == Qt.Key.Key_Down else -1)) % n)
            return
        super().keyPressEvent(e)

    def go(self) -> None:
        i = self.list.currentItem()
        self.accept()
        if i:
            i.data(Qt.ItemDataRole.UserRole).trigger()


class Window(QMainWindow):
    def __init__(self, settings: QSettings | None = None):
        super().__init__()
        self.settings = settings or QSettings("Muhammad Saad Jadoon", "DemandPulse")
        self.state = State()
        self.jobs = Jobs()
        self.path: str | None = None
        self.commands: list[QAction] = []
        self.setWindowTitle("DemandPulse")
        self.setMinimumSize(1080, 660)
        self.resize(1480, 920)
        self.setAcceptDrops(True)
        self._menus()

        self.start = Start(self.state)
        self.start.sample.connect(self.open_sample)
        self.start.browse.connect(self.browse)
        self.start.recent.connect(self.open_path)
        self.pages = QStackedWidget()
        self.pages.setObjectName("canvas")
        self.views = [SeriesView(self.state), RhythmView(self.state), ChangesView(self.state), StrategiesView(self.state), ForecastView(self.state)]
        for v, height in zip(self.views, (400, 560, 620, 600, 400), strict=True):  # a low window scrolls instead of squeezing
            v.setMinimumHeight(height)
            area = QScrollArea()
            area.setWidgetResizable(True)
            area.setFrameShape(QFrame.Shape.NoFrame)
            area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            area.setWidget(v)
            self.pages.addWidget(area)
        self.views[4].save.clicked.connect(self.export_csv)
        self.inspector = Inspector(self.state)
        self.inspector.wanted.connect(self.study)
        self.inspector.stop.connect(self.stop)

        self.film = Film(self.state)
        self.strip = QScrollArea()
        self.strip.setObjectName("film")
        self.strip.setFrameShape(QFrame.Shape.NoFrame)
        self.strip.setWidget(self.film)
        self.strip.setFixedHeight(Film.HEIGHT + 13)
        self.strip.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.strip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.strip.viewport().setStyleSheet("background: transparent;")
        self.strip.wheelEvent = self._roll

        work = QWidget()
        box = QVBoxLayout(work)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        box.addWidget(self._bar())
        box.addLayout(row(self.pages, self.inspector, gap=0), 1)
        box.addWidget(self.strip)
        box.addWidget(self._status())
        self.stack = QStackedWidget()
        self.stack.addWidget(self.start)
        self.stack.addWidget(work)
        self.setCentralWidget(self.stack)

        self.state.hovered.connect(self._read)
        self.state.ranged.connect(self._read)
        self.state.ranged.connect(self._follow)
        self.jobs.busy.connect(self.inspector.busy)
        self.jobs.step.connect(self.inspector.step)
        self.jobs.done.connect(self._done)
        self.jobs.failed.connect(self.inspector.failed)
        g = self.settings.value("geometry")
        if g:
            self.restoreGeometry(g)
        self._recent()
        self._enable()

    # -- building
    def _act(self, menu, name: str, go, key: str = "", icon: str = "", need: str = "") -> QAction:
        a = QAction(name, self)
        if key:
            a.setShortcut(QKeySequence(key))
        if icon:
            a.setIcon(th.icon(icon))
            a.setProperty("glyph", icon)
        a.setProperty("need", need)
        a.triggered.connect(lambda _=False: go())
        menu.addAction(a)
        self.commands.append(a)
        return a

    def _menus(self) -> None:
        bar = self.menuBar()
        m = bar.addMenu("&File")
        self._act(m, "&Open…", self.browse, "Ctrl+O", "folder-open")
        self.recents = m.addMenu("Open &recent")
        sub = m.addMenu("Open &example")
        for s in SAMPLES:
            self._act(sub, f"Open {s.title}", lambda s=s: self.open_sample(s.id))
        m.addSeparator()
        self._act(m, "&Save study…", self.save, "Ctrl+S", "save", "series")
        self._act(m, "Export &forecast (CSV)…", self.export_csv, "Ctrl+E", "file-down", "study")
        self._act(m, "Export &report (PDF)…", self.export_pdf, "Ctrl+P", "file-text", "study")
        m.addSeparator()
        self._act(m, "&Close study", self.close_study, "Ctrl+W", "x", "series")
        self._act(m, "&Quit", self.close, "Ctrl+Q")
        m = bar.addMenu("&View")
        self.mode_acts = [self._act(m, f"Show {n}", lambda i=i: self.mode(i), f"Ctrl+{i + 1}", "", "series") for i, n in enumerate(MODES)]
        m.addSeparator()
        self._act(m, "Show all days", lambda: self.state.look(0, self.state.end), "Ctrl+0", "", "series")
        self._act(m, "Show the last year", lambda: self.state.look(self.state.end - 365, self.state.end), "Ctrl+9", "", "series")
        self._act(m, "Next change", lambda: self._jump(1), "N", "flag", "study")
        self._act(m, "Previous change", lambda: self._jump(-1), "Shift+N", "", "study")
        m.addSeparator()
        self._act(m, "Hide or show inspector", lambda: self.inspector.setVisible(not self.inspector.isVisible()), "Ctrl+I", "panel-right", "series")
        self._act(m, "Hide or show filmstrip", lambda: self.strip.setVisible(not self.strip.isVisible()), "Ctrl+F", "film", "series")
        self._act(m, "Light or dark colours", self.flip, "Ctrl+L", "sun")
        m = bar.addMenu("&Help")
        self._act(m, "Find a command…", self.palette_open, "Ctrl+K", "search")
        self._act(m, "How to read the strategies", self.explain, "F1", "info")
        self._act(m, "About DemandPulse", self.about)

    def _bar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("bar")
        self.mark = QToolButton()
        self.mark.setIcon(th.logo(26))
        self.mark.setIconSize(self.mark.iconSize() * 1.35)
        self.mark.setToolTip("Back to the start window")
        self.mark.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.mark.setAccessibleName("Back to the start window")
        self.mark.clicked.connect(self.close_study)
        self.doc = label("", "h3")
        modes = QWidget()
        modes.setObjectName("modes")
        self.tabs = QButtonGroup(self)
        tabs = []
        for i, n in enumerate(MODES):
            b = QPushButton(n)
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setToolTip(f"Ctrl+{i + 1}")
            self.tabs.addButton(b, i)
            tabs.append(b)
        self.tabs.idClicked.connect(self.mode)
        modes.setLayout(row(*tabs, gap=2))
        self.tools = []
        for icon, tip, go in (("search", "Find a command (Ctrl+K)", self.palette_open), ("sun", "Light or dark colours (Ctrl+L)", self.flip), ("save", "Save study (Ctrl+S)", self.save), ("file-text", "Export report as PDF (Ctrl+P)", self.export_pdf)):
            b = QToolButton()
            b.setIcon(th.icon(icon))
            b.setProperty("glyph", icon)
            b.setToolTip(tip)
            b.setAccessibleName(tip)
            b.setIconSize(b.iconSize() * 1.15)
            b.clicked.connect(lambda _=False, go=go: go())
            self.tools.append(b)
        left = QWidget()
        left.setFixedWidth(330)
        left.setLayout(row(self.mark, self.doc, None, gap=8))
        right = QWidget()
        right.setFixedWidth(330)
        right.setLayout(row(None, *self.tools, gap=4))
        box = QHBoxLayout(bar)
        box.setContentsMargins(12, 0, 12, 0)
        box.addWidget(left)
        box.addStretch(1)
        box.addWidget(modes)
        box.addStretch(1)
        box.addWidget(right)
        return bar

    def _status(self) -> QWidget:
        f = QFrame()
        f.setObjectName("status")
        self.read, self.hint, self.span = QLabel(""), QLabel("Scroll to zoom, drag to move, double-click to see everything"), QLabel("")
        box = QHBoxLayout(f)
        box.setContentsMargins(18, 6, 18, 6)
        box.addWidget(self.read, 1)
        box.addWidget(self.hint)
        box.addStretch(1)
        box.addWidget(self.span)
        return f

    # -- what the window does
    def mode(self, i: int) -> None:
        self.pages.setCurrentIndex(i)
        self.tabs.button(i).setChecked(True)
        if i < 4:
            self.views[i].findChild(TimeChart).setFocus()

    def _enable(self) -> None:
        for a in self.commands:
            need = a.property("need")
            a.setEnabled(not need or (need == "series" and self.state.series is not None) or (need == "study" and self.state.study is not None))
        self.tools[2].setEnabled(self.state.series is not None)
        self.tools[3].setEnabled(self.state.study is not None)

    def browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open demand data", self.settings.value("folder", str(Path.home())), KINDS)
        if path:
            self.open_path(path)

    def open_path(self, path: str) -> None:
        self.settings.setValue("folder", str(Path(path).parent))
        try:
            if path.lower().endswith(".dpulse"):
                s, plan = open_study(path)
                self._remember(path)
                self.show_series(s, plan, path)
                return
            d = Importer(self.state, path, read_table(path), self)
        except DataError as e:
            self._forget(path)
            self.trouble("The file could not be opened", str(e))
            return
        if d.exec() == QDialog.DialogCode.Accepted and d.series:
            self._remember(path)
            self.show_series(d.result_series())

    def open_sample(self, which: str) -> None:
        self.show_series(load(which))

    def show_series(self, s: Series, plan: Plan | None = None, path: str | None = None) -> None:
        self.jobs.cancel()
        self.path = path
        self.state.open(s)
        self.inspector.set_plan(plan or suggest(s))
        self.doc.setText(self.doc.fontMetrics().elidedText(s.name, Qt.TextElideMode.ElideRight, 270))
        self.doc.setToolTip(s.name)
        self.setWindowTitle(f"{s.name} – DemandPulse")
        self.stack.setCurrentIndex(1)
        self.mode(0)
        self._enable()
        self.strip.horizontalScrollBar().setValue(10**6)
        self.study(self.inspector.plan)

    def study(self, plan: Plan) -> None:
        if self.state.series:
            self.jobs.start(self.state.series, plan)

    def stop(self) -> None:
        self.jobs.cancel()
        if self.state.study:
            self.inspector.set_plan(self.state.study.plan)
            self.inspector.show_study()
        else:
            self.inspector.failed("Stopped before the first result. Change a setting to start again.")

    def _done(self, st) -> None:
        self.state.set_study(st)
        self._enable()

    def close_study(self) -> None:
        self.jobs.cancel()
        self.state.series = self.state.study = None
        self.setWindowTitle("DemandPulse")
        self._recent()
        self.stack.setCurrentIndex(0)
        self._enable()

    def save(self) -> None:
        if not self.state.series:
            return
        first = self.path or str(Path(self.settings.value("folder", str(Path.home()))) / f"{_plain(self.state.series.name)}.dpulse")
        path, _ = QFileDialog.getSaveFileName(self, "Save study", first, "DemandPulse study (*.dpulse)")
        if path:
            path = path if path.endswith(".dpulse") else path + ".dpulse"
            if self._write(path, lambda: save_study(path, self.state.series, self.inspector.plan)):
                self.path = path
                self._remember(path)

    def export_csv(self) -> None:
        self._export("Export forecast", "forecast.csv", "CSV table (*.csv)", lambda p: export_csv(p, self.state.study))

    def export_pdf(self) -> None:
        self._export("Export report", "report.pdf", "PDF document (*.pdf)", lambda p: export_pdf(p, self.state))

    def _export(self, title: str, end: str, kind: str, go) -> None:
        if not self.state.study:
            return
        first = Path(self.settings.value("folder", str(Path.home()))) / f"{_plain(self.state.series.name)} {end}"
        path, _ = QFileDialog.getSaveFileName(self, title, str(first), kind)
        if path:
            path = path if path.lower().endswith(first.suffix) else path + first.suffix
            self._write(path, lambda: go(path))

    def _write(self, path: str, go) -> bool:
        try:
            go()
        except OSError as e:
            self.trouble("The file could not be saved", f"{e.strerror or e}. Close it in other programs, or choose another folder.")
            return False
        self.say(f"Saved {Path(path).name}")
        return True

    def trouble(self, title: str, text: str) -> None:
        m = QMessageBox(self)
        m.setWindowTitle("DemandPulse")
        m.setIcon(QMessageBox.Icon.Warning)
        m.setText(title)
        m.setInformativeText(text)
        m.exec()

    def say(self, s: str) -> None:
        self.hint.setText(s)

    def _jump(self, way: int) -> None:
        st = self.state.study
        if not st or not st.changes:
            self.say("No change was found in this series")
            return
        mid = (self.state.t0 + self.state.t1) / 2
        whole = self.state.t1 - self.state.t0 > 0.9 * self.state.end
        at = [(c["change"] + c["at"]) / 2 for c in st.changes]
        more = at if whole else [a for a in at if (a - mid) * way > 2]
        go = (min if way > 0 else max)(more or at)
        self.state.look(go - 130, go + 130)

    def _follow(self) -> None:
        """Keeps the months in view visible in the filmstrip."""
        months = self.state.months
        if not months or self.film.underMouse():
            return
        inside = [i for i, m in enumerate(months) if m["end"] > self.state.t0 and m["at"] < self.state.t1]
        if inside and len(inside) < len(months):
            self.strip.ensureVisible(round((inside[0] + inside[-1] + 1) / 2 * Film.STEP), 20, self.strip.width() // 2, 0)

    def _roll(self, e) -> None:
        bar = self.strip.horizontalScrollBar()
        d = e.angleDelta()
        bar.setValue(bar.value() - (d.y() or d.x()))
        e.accept()

    def _read(self) -> None:
        s = self.state
        if not s.series:
            return
        d = s.hover
        if d is None:
            self.read.setText("")
        elif d < len(s.series):
            v = s.series.y[d]
            self.read.setText(f"{nice_day(s.date(d))}: " + (f"{v:,.0f} {s.series.unit}" if np.isfinite(v) else "no usable value"))
        else:
            self.read.setText(f"{nice_day(s.date(d))}: {s.study.ahead['mid'][d - len(s.series)]:,.0f} {s.series.unit} expected")
        a, b = int(round(s.t0)), int(round(s.t1)) - 1
        self.span.setText(f"{nice_day(s.date(a))} to {nice_day(s.date(b))}, {b - a + 1:,} days in view")

    # -- recent files
    def _files(self) -> list[str]:
        v = self.settings.value("recent", [])
        return [v] if isinstance(v, str) else list(v or [])

    def _remember(self, path: str) -> None:
        self.settings.setValue("recent", [path, *[f for f in self._files() if f != path]][:8])
        self._recent()

    def _forget(self, path: str) -> None:
        if not Path(path).exists():
            self.settings.setValue("recent", [f for f in self._files() if f != path])
            self._recent()

    def _recent(self) -> None:
        files = self._files()
        self.recents.clear()
        for f in files:
            self.recents.addAction(Path(f).name, lambda f=f: self.open_path(f)).setToolTip(f)
        self.recents.setEnabled(bool(files))
        if hasattr(self, "start"):
            self.start.refresh(files)

    # -- looks and help
    def flip(self) -> None:
        from PySide6.QtWidgets import QApplication

        which = "light" if th.name() == "dark" else "dark"
        self.settings.setValue("theme", which)
        th.apply(QApplication.instance(), which)
        for w in [*self.commands, *self.tools]:
            g = w.property("glyph")
            if g:
                w.setIcon(th.icon(g))
        self.start.open.setIcon(th.icon("folder-open", "on_accent"))
        self.state.themed.emit()
        self.start.update()

    def palette_open(self) -> None:
        d = Commands(self)
        c = self.geometry().center()
        d.move(c.x() - 280, self.geometry().top() + 130)
        d.exec()

    def explain(self) -> None:
        d = QDialog(self)
        d.setWindowTitle("How to read the strategies")
        d.setFixedWidth(600)
        parts = []
        for k in ("static", "rolling", "growing", "adaptive", "naive"):
            parts += [label(POLICIES[k], "h3"), label(HELP[k], "soft", True), 4]
        parts.append(label("The error is the sum of all forecast errors as a share of all demand. Lower is better. Every strategy lives through the same history and never sees a day before it has passed.", "soft", True))
        box = column(label("Five ways to keep a forecast up to date", "h1"), 6, *parts, gap=5)
        box.setContentsMargins(28, 24, 28, 26)
        d.setLayout(box)
        d.exec()

    def about(self) -> None:
        d = QDialog(self)
        d.setWindowTitle("About DemandPulse")
        d.setFixedWidth(440)
        pic = QLabel()
        pic.setPixmap(th.logo(72))
        text = f"Version {__version__}\n\nMade by Muhammad Saad Jadoon\nUniversity of Haripur\n\n© 2027 Muhammad Saad Jadoon. All rights reserved.\nThis project is not open source.\n\nYour files stay on this computer. DemandPulse never uses the internet."
        box = column(pic, label("DemandPulse", "h1"), label(text, "soft", True), gap=10)
        box.setContentsMargins(30, 28, 30, 28)
        d.setLayout(box)
        d.exec()

    # -- system events
    def dragEnterEvent(self, e) -> None:
        if e.mimeData().hasUrls() and e.mimeData().urls()[0].isLocalFile():
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        self.open_path(e.mimeData().urls()[0].toLocalFile())

    def closeEvent(self, e) -> None:
        self.settings.setValue("geometry", self.saveGeometry())
        self.jobs.finish()
        self.start.loader.wait(5000)
        super().closeEvent(e)


def _plain(s: str) -> str:
    return "".join(c if c.isalnum() or c in " -_" else "" for c in s).strip() or "study"

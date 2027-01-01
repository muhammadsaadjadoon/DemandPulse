"""The panel on the right: what came out, and everything that can be changed."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QComboBox, QFrame, QProgressBar, QScrollArea, QSlider, QVBoxLayout, QWidget

from ..engine.drift import DETECTORS, LIMITS
from ..engine.learn import LEARNERS
from ..engine.study import suggest
from ..engine.walk import POLICIES, Plan
from . import theme as th
from .bits import Segments, StrategyRow, button, column, hold, label, row, rule
from .state import State

WINDOWS = [(182, "Half a year"), (365, "One year"), (730, "Two years")]
EVERY = [(7, "Every week"), (28, "Every 4 weeks"), (91, "Every 13 weeks")]
HELP = {
    "static": "Trained once, on the first period, and never again.",
    "rolling": "Trained again on a fixed schedule, always on the most recent window.",
    "growing": "Trained again on a fixed schedule, on everything seen so far.",
    "adaptive": "Trained on the same schedule, and at once when the drift detector raises the alarm. It then learns the new week from the days after the change only.",
    "naive": "No model at all: the same weekday of the last known week. A useful forecast must beat it.",
}


class Inspector(QFrame):
    wanted = Signal(object)  # a Plan to run
    stop = Signal()

    def __init__(self, state: State):
        super().__init__()
        self.state = state
        self.plan = Plan()
        self.setObjectName("inspector")
        self.setFixedWidth(338)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        outer.addWidget(area)
        body = QWidget()
        body.setObjectName("body")
        area.setWidget(body)

        self.head = label("", "h2", True)
        self.why = label("", "small", True)
        self.rows = {k: StrategyRow(k, POLICIES[k]) for k in ("adaptive", "rolling", "growing", "static", "naive")}
        for k, r in self.rows.items():
            r.setToolTip(HELP[k])
            r.setChecked(state.visible[k])
            r.toggled.connect(lambda on, k=k: state.toggle(k, on))

        self.ahead = Segments([(7, "7 days"), (14, "14 days"), (28, "28 days")], "Forecast ahead")
        self.ahead.picked.connect(lambda v: self.change(horizon=v))
        self.learner = Segments(list(LEARNERS.items()), "Model")
        self.learner.picked.connect(lambda v: self.change(learner=v))
        self.learner.setToolTip("All strategies use the same model, so that only the training data differs. Boosted trees take about a minute.")
        self.train = QSlider(Qt.Orientation.Horizontal)
        self.train.setAccessibleName("First training period in weeks")
        self.train_text = label("", "small")
        self.train.valueChanged.connect(self._train)
        self.window = self._combo(WINDOWS, "window_days", "Rolling window")
        self.every = self._combo(EVERY, "every_days", "Retrain schedule")
        self.detector = self._combo(list(DETECTORS.items()), "detector", "Drift detector")
        self.limit = QSlider(Qt.Orientation.Horizontal)
        self.limit.setRange(50, 200)
        self.limit.setAccessibleName("Alarm limit in percent of the calibrated value")
        self.limit.setToolTip("Lower: finds changes earlier, with more false alarms. Higher: the opposite.")
        self.limit_text = label("", "small")
        self.limit.valueChanged.connect(self._limit)
        self.reset = button("Reset settings", "rotate-ccw")
        self.reset.clicked.connect(lambda: self.set_plan(suggest(self.state.series), run=True) if self.state.series else None)

        self.task = label("", "small", True)
        self.meter = QProgressBar()
        self.meter.setTextVisible(False)
        self.meter.setRange(0, 1000)
        self.halt = button("Stop", "square")
        self.halt.clicked.connect(self.stop)
        self.work = hold(column(self.task, self.meter, self.halt, gap=8))
        self.work.hide()

        legend = label("Error / trained", "small")
        box = column(
            self.head, self.why, self.work, 8, row(label("Strategies", "h3"), None, legend), column(*self.rows.values(), gap=0), 4, rule(), 4,
            label("Forecast ahead", "h3"), self.ahead, 4, label("Model", "h3"), self.learner, 4,
            row(label("First training", "h3"), None, self.train_text), self.train, 4, label("Rolling window", "h3"), self.window, 4,
            label("Retrain schedule", "h3"), self.every, 4, label("Drift detector", "h3"), self.detector, 2,
            row(label("Alarm limit", "h3"), None, self.limit_text), self.limit, 8, self.reset, None,
        )  # fmt: skip
        box.setContentsMargins(18, 18, 16, 18)
        body.setLayout(box)

        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(lambda: self.wanted.emit(self.plan))
        state.studied.connect(self.show_study)
        state.opened.connect(self._opened)
        state.themed.connect(self._themed)

    def _combo(self, options, key: str, name: str) -> QComboBox:
        c = QComboBox()
        for v, s in options:
            c.addItem(s, v)
        c.setAccessibleName(name)
        c.setCursor(Qt.CursorShape.PointingHandCursor)
        c.activated.connect(lambda _: self.change(**{key: c.currentData()}))
        c.wheelEvent = lambda e: e.ignore()
        return c

    def _opened(self) -> None:
        self.head.setText("Studying the series")
        self.why.setText("")
        for r in self.rows.values():
            r.set("", "", False)

    def change(self, **what) -> None:
        if "detector" in what:
            what["limit"] = None
        self.set_plan(replace(self.plan, **what), run=True)

    def _train(self, weeks: int) -> None:
        self.train_text.setText(f"{weeks} weeks")
        if weeks * 7 != self.plan.train_days:
            self.plan = replace(self.plan, train_days=weeks * 7)
            self.timer.start(350)

    def _limit(self, percent: int) -> None:
        base = LIMITS[self.plan.detector]
        self.limit_text.setText(f"{base * percent / 100:g}" + (", calibrated" if percent == 100 else ""))
        now = None if percent == 100 else round(base * percent / 100, 3)
        if now != self.plan.limit:
            self.plan = replace(self.plan, limit=now)
            self.timer.start(350)

    def set_plan(self, plan: Plan, run: bool = False) -> None:
        self.plan = plan
        for w in (self.train, self.limit):
            w.blockSignals(True)
        self.ahead.set(plan.horizon)
        self.learner.set(plan.learner)
        if self.state.series:
            top = (len(self.state.series) - 12 * plan.horizon) // 7
            self.train.setRange(26, max(26, top))
        self.train.setValue(plan.train_days // 7)
        if plan.train_days > self.train.maximum() * 7:
            self.plan = replace(self.plan, train_days=self.train.maximum() * 7)
        self.train_text.setText(f"{self.plan.train_days // 7} weeks")
        for c, v in ((self.window, plan.window_days), (self.every, plan.every_days), (self.detector, plan.detector)):
            c.setCurrentIndex(max(0, c.findData(v)))
        base = LIMITS[plan.detector]
        percent = 100 if plan.limit is None else round(100 * plan.limit / base)
        self.limit.setValue(percent)
        self.limit_text.setText(f"{base if plan.limit is None else plan.limit:g}" + (", calibrated" if percent == 100 else ""))
        for w in (self.train, self.limit):
            w.blockSignals(False)
        if run:
            self.timer.start(0)

    def show_study(self) -> None:
        st = self.state.study
        self.head.setText(f"Use {POLICIES[st.advice]}")
        self.why.setText(st.advice_why)
        for k, r in self.rows.items():
            r.set(f"{st.table[k]['wape'] * 100:.1f}%", str(st.table[k]["trained"]), k == st.advice)

    def busy(self, on: bool) -> None:
        self.work.setVisible(on)
        if on:
            self.meter.setValue(0)
            self.task.setText("Starting")

    def step(self, s: str, share: float) -> None:
        self.task.setText(s)
        self.meter.setValue(round(share * 1000))

    def failed(self, message: str) -> None:
        self.head.setText("This did not work")
        self.why.setText(message)

    def _themed(self) -> None:
        for b in (self.reset, self.halt):
            b.setIcon(th.icon(b.property("glyph")))
        for r in self.rows.values():
            r.update()


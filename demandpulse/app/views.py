"""The five workspaces."""

from __future__ import annotations

import json

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHeaderView, QScrollArea, QSizePolicy, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from ..engine.drift import DETECTORS
from ..engine.study import WEEK, describe_change
from ..engine.walk import POLICIES
from . import theme as th
from .bits import button, column, hold, label, row
from .charts import Ahead, Carpet, ErrorChart, Gains, Overview, ScoreChart, Timeline, WeekShape
from .state import MONTHS, State, nice_day


def table(heads: list[str], name: str) -> QTableWidget:
    t = QTableWidget(0, len(heads))
    t.setHorizontalHeaderLabels(heads)
    t.setProperty("kind", "bare")
    t.setAccessibleName(name)
    t.verticalHeader().hide()
    t.setShowGrid(False)
    t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    t.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    t.setHorizontalScrollMode(QTableWidget.ScrollMode.ScrollPerPixel)
    t.horizontalHeader().setHighlightSections(False)
    for i in range(len(heads)):
        t.horizontalHeaderItem(i).setTextAlignment((Qt.AlignmentFlag.AlignLeft if i == 0 else Qt.AlignmentFlag.AlignRight) | Qt.AlignmentFlag.AlignVCenter)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    t.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    return t


def fill(t: QTableWidget, rows: list[list[str]], strong: int | None = None) -> None:
    t.setRowCount(len(rows))
    for i, r in enumerate(rows):
        for j, s in enumerate(r):
            it = QTableWidgetItem(s)
            it.setTextAlignment((Qt.AlignmentFlag.AlignLeft if j == 0 else Qt.AlignmentFlag.AlignRight) | Qt.AlignmentFlag.AlignVCenter)
            it.setFont(th.font(14, 700 if i == strong else 400))
            t.setItem(i, j, it)
        t.setRowHeight(i, 35)


class View(QWidget):
    def __init__(self, state: State):
        super().__init__()
        self.state = state
        self.setObjectName("page")
        self.h1 = label("", "h1")
        self.sub = label("", "soft", True)
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(26, 20, 22, 14)
        self.box.setSpacing(6)
        self.top = row(column(self.h1, self.sub, gap=4), gap=14)
        self.box.addLayout(self.top)
        self.box.addSpacing(8)
        state.opened.connect(self.fresh)
        state.studied.connect(self.fresh)

    def fresh(self) -> None:
        raise NotImplementedError


class SeriesView(View):
    def __init__(self, state: State):
        super().__init__(state)
        self.chart = Timeline(state)
        self.box.addWidget(self.chart, 1)
        self.box.addWidget(Overview(state))

    def fresh(self) -> None:
        s, st = self.state.series, self.state.study
        self.h1.setText(s.name)
        y = s.y[np.isfinite(s.y)]
        text = f"{nice_day(s.days[0])} to {nice_day(s.days[-1])}. {len(s):,} days, {y.mean():,.0f} {s.unit or 'units'} on an average day."
        if st and st.changes:
            n = len(st.changes)
            text += f" The weekly rhythm changed {'once' if n == 1 else f'{n} times'}."
        elif st:
            text += " No lasting change of the weekly rhythm was found."
        self.sub.setText(text)


class RhythmView(View):
    def __init__(self, state: State):
        super().__init__(state)
        self.carpet = Carpet(state)
        self.carpet.picked.connect(self.pick)
        self.shape = WeekShape(state, 190)
        self.lead = label("", "h2", True)
        self.note = label("Click a month to choose B. Hold Shift and click to choose A.", "small", True)
        self.box.addWidget(self.carpet, 3)
        self.box.addSpacing(6)
        side = hold(column(self.lead, self.note, None, gap=8))
        side.setFixedWidth(290)
        self.box.addLayout(row(self.shape, side, gap=24), 2)

    def fresh(self) -> None:
        st, months = self.state.study, self.state.months
        self.h1.setText("Weekly rhythm")
        self.sub.setText("Each column is a month. Orange means more than the average of that week, blue means less. A change of the rhythm is a change of the colours.")
        full = [i for i, m in enumerate(months) if None not in m["shape"]]
        if not full:
            return
        if st and st.changes:
            c = max(st.changes, key=lambda c: c["score"])["change"]
            b = next((i for i in full if months[i]["at"] > c), full[-1])
            same = [i for i in full if i < b and months[i]["end"] <= c and months[i]["month"][5:] == months[b]["month"][5:]]
            a = same[-1] if same else full[0]
        else:
            a, b = full[max(0, len(full) - 13)], full[-1]
        self.carpet.pick = {"a": a, "b": b}
        self.compare()

    def pick(self, name: str, m: int) -> None:
        self.carpet.pick[name] = m
        self.carpet.update()
        self.compare()

    def compare(self) -> None:
        a, b = (self.state.months[self.carpet.pick[k]] for k in ("a", "b"))
        clean = lambda m: [np.nan if v is None else v for v in m["shape"]]  # noqa: E731
        title = lambda m: f"{MONTHS[int(m['month'][5:]) - 1]} {m['month'][:4]}"  # noqa: E731
        x, y = np.array(clean(a)), np.array(clean(b))
        self.shape.set(x, y, (f"A, {title(a)}", f"B, {title(b)}"))
        move = y - x
        if np.isfinite(move).any():
            d = int(np.nanargmax(np.abs(move)))
            self.lead.setText(f"{WEEK[d]}s went from {x[d] * 100:.0f}% to {y[d] * 100:.0f}% of an average day")


class ChangesView(View):
    def __init__(self, state: State):
        super().__init__(state)
        self.chart = ScoreChart(state)
        self.box.addWidget(self.chart, 5)
        self.box.addSpacing(8)
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setFrameShape(QFrame.Shape.NoFrame)
        self.area.setMinimumHeight(228)
        self.area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.trust = table(["Detector", "Sudden", "Gradual", "Days late", "False"], "How the detectors did on invented series")
        self.trust.setFixedHeight(182)
        self.trust.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side = hold(column(label("How reliable is each detector?", "h3"), self.trust, label("Changes found in 60 invented series of each kind, the usual delay, and false alarms per year.", "small", True), None, gap=4))
        side.setFixedWidth(412)
        self.box.addLayout(row(self.area, side, gap=22), 4)
        self.facts = json.loads((th.ASSETS / "detectors.json").read_text(encoding="utf-8"))["detectors"]
        state.themed.connect(self.fresh)

    def fresh(self) -> None:
        st = self.state.study
        self.h1.setText("Changes")
        if not st:
            self.sub.setText("")
            return
        self.sub.setText(
            "Once a week the detector looks at the latest forecast errors. When they follow the weekday, the old rhythm no longer holds."
            if st.plan.detector == "shape"
            else "Once a week the detector compares the latest forecast errors with the errors the model made when it was new."
        )
        strong = list(DETECTORS).index(st.plan.detector)
        late = lambda v: "none found" if v is None else f"{v:.0f}"  # noqa: E731
        fill(
            self.trust,
            [
                [DETECTORS[k], f"{self.facts[k]['sudden']['found']:.0%}", f"{self.facts[k]['gradual']['found']:.0%}", late(self.facts[k]["sudden"]["delay"]), f"{self.facts[k]['false_per_year']:.2f}"]
                for k in DETECTORS
            ],
            strong,
        )
        inner = QWidget()
        inner.setObjectName("page")
        cards = [self.card(i) for i in range(len(st.changes))]
        if cards:
            box = row(*cards, None, gap=20)
        else:
            box = column(
                label("No lasting change found", "h2"),
                label("The weekly rhythm of the first training period still holds at the end. A lower alarm limit would also show smaller changes, with more false alarms.", "soft", True),
                None,
            )
        inner.setLayout(box)
        self.area.setWidget(inner)

    def card(self, i: int) -> QWidget:
        st, c = self.state.study, self.state.study.changes[i]
        d = describe_change(st, i)
        go = button(f"Change {i + 1}", "flag")
        go.setToolTip("Show these weeks")
        go.clicked.connect(lambda: self.state.look(c["change"] - 120, c["at"] + 120))
        shape = WeekShape(self.state, 96, compact=True)
        shape.set(d["before"], d["after"])
        day, a, b = d["moved"][0]
        truth = ""
        if st.series.truth:
            near = min(st.series.truth, key=lambda t: abs(t["at"] - c["change"]))
            off = abs(near["at"] - c["change"])
            truth = f" The true day is {nice_day(np.datetime64(near['day']))}" + (", found exactly." if off == 0 else f", {off} {'day' if off == 1 else 'days'} away.")
        w = hold(
            column(
                row(go, None),
                label(f"Began about {nice_day(st.series.days[c['change']])}", "h3"),
                label(f"{day}s moved from {a * 100:.0f}% to {b * 100:.0f}% of an average day. Noticed after {d['late']} days.{truth}", "small", True),
                shape,
                None,
                gap=5,
            )
        )
        w.setFixedWidth(206)
        w.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        return w


class StrategiesView(View):
    def __init__(self, state: State):
        super().__init__(state)
        self.box.addWidget(ErrorChart(state), 5)
        self.box.addSpacing(8)
        self.numbers = table(["Strategy", "Error", "Before", "After", "Mean error", "Trained"], "Errors of every strategy")
        self.numbers.horizontalHeaderItem(1).setToolTip("WAPE: the sum of all errors as a share of the sum of demand")
        self.numbers.horizontalHeaderItem(2).setToolTip("The same error on the days before the first change")
        self.numbers.horizontalHeaderItem(3).setToolTip("The same error on the days after the first change")
        self.numbers.horizontalHeaderItem(4).setToolTip("MAE: the average distance between forecast and reality, in units per day")
        self.numbers.setMinimumHeight(218)
        left = hold(column(self.numbers, None, gap=4))
        left.setFixedWidth(500)
        self.box.addLayout(row(left, hold(column(label("Is the difference real?", "h3"), Gains(state), gap=6)), gap=34), 4)
        state.themed.connect(self.fresh)

    def fresh(self) -> None:
        st = self.state.study
        self.h1.setText("Strategies")
        if not st:
            self.sub.setText("")
            return
        days = st.table["static"]["days"]
        self.sub.setText(f"All strategies use the same model and were tested on the same {days:,} days, {st.plan.horizon} days ahead, without seeing the future.")
        pct = lambda v: "" if v is None or not np.isfinite(v) else f"{v * 100:.1f}%"  # noqa: E731
        order = ["adaptive", "rolling", "growing", "static", "naive"]
        fill(
            self.numbers,
            [[POLICIES[k], pct(v["wape"]), pct(v.get("before")), pct(v.get("after")), f"{v['mae']:,.1f}" if v["mae"] < 100 else f"{v['mae']:,.0f}", str(v["trained"])] for k in order for v in [st.table[k]]],
            order.index(st.best),
        )


class ForecastView(View):
    def __init__(self, state: State):
        super().__init__(state)
        self.save = button("Export forecast", "file-down", main=True)
        self.top.addStretch(1)
        self.top.addWidget(self.save, 0, Qt.AlignmentFlag.AlignTop)
        self.list = table(["Day", "Forecast", "80% range"], "Forecast for every day")
        self.list.setFixedWidth(372)
        self.foot = label("", "small", True)
        self.box.addLayout(row(Ahead(state), self.list, gap=20), 1)
        self.box.addWidget(self.foot)
        state.themed.connect(self.fresh)

    def fresh(self) -> None:
        s, st = self.state.series, self.state.study
        self.h1.setText("Forecast")
        self.save.setEnabled(bool(st and st.ahead["days"]))
        self.save.setIcon(th.icon("file-down", "on_accent"))
        if not st:
            self.sub.setText("")
            self.list.setRowCount(0)
            return
        a = st.ahead
        if a["days"]:
            total = sum(a["mid"])
            first, last = (np.datetime64(a["days"][i]) for i in (0, -1))
            self.h1.setText(f"{total:,.0f} {s.unit or 'units'} in the next {len(a['days'])} days")
            self.sub.setText(f"{nice_day(first)} to {nice_day(last)}, made by the strategy {POLICIES[st.advice]}.")
        fill(
            self.list,
            [
                [f"{WEEK[(int(np.datetime64(d).astype(int)) + 3) % 7][:3]} {nice_day(np.datetime64(d))}", f"{m:,.0f}", f"{lo:,.0f} to {hi:,.0f}"]
                for d, m, lo, hi in zip(a["days"], a["mid"], a["low"], a["high"], strict=True)
            ],
        )
        self.foot.setText(
            f"The range is built to hold 8 of 10 days. In the past it held {st.coverage * 100:.0f}%. Public holidays and the weather are not part of the model." if np.isfinite(st.coverage) else ""
        )

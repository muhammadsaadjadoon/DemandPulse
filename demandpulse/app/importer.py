"""Choosing what the columns of a file mean. The series is built again after every choice, so mistakes show at once."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtWidgets import QComboBox, QDialog, QHBoxLayout, QLineEdit, QTableWidget, QTableWidgetItem

from ..engine.data import DataError, Series, build, guess
from .bits import button, column, hold, label, row
from .charts import Thumb
from .state import State, centred, nice_day

ROWS = "Number of rows per day"
ALL = "All together"


class Importer(QDialog):
    def __init__(self, state: State, path: str, data: pd.DataFrame, parent=None):
        super().__init__(parent)
        self.data, self.series = data, None
        self.setWindowTitle(f"Open {Path(path).name}")
        self.resize(1040, 640)
        g = guess(data)
        self.view = QTableWidget(min(60, len(data)), len(data.columns))
        self.view.setAccessibleName("First rows of the file")
        self.view.setHorizontalHeaderLabels(list(data.columns))
        self.view.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.view.verticalHeader().hide()
        for i in range(self.view.rowCount()):
            for j in range(len(data.columns)):
                v = data.iat[i, j]
                self.view.setItem(i, j, QTableWidgetItem("" if pd.isna(v) else str(v)[:80]))
        self.view.resizeColumnsToContents()

        names = list(data.columns)
        self.date, self.value, self.group, self.member = (QComboBox() for _ in range(4))
        self.date.addItems(g["dates"] + [n for n in names if n not in g["dates"]])
        self.value.addItem(ROWS, None)
        for n in g["numbers"] + [n for n in names if n not in g["numbers"] and n not in g["dates"]]:
            self.value.addItem(n, n)
        if g["date"]:
            self.date.setCurrentText(g["date"])
        if g["value"]:
            self.value.setCurrentText(g["value"])
        self.group.addItem(ALL, None)
        for n in g["groups"]:
            self.group.addItem(n, n)
        for w, n in ((self.date, "Date column"), (self.value, "Value column"), (self.group, "Filter column"), (self.member, "Filter value")):
            w.setAccessibleName(n)
        self.name = QLineEdit(Path(path).stem.replace("_", " ").replace("-", " ").strip().capitalize())
        self.name.setAccessibleName("Name of the series")
        self.unit = QLineEdit("units" if not g["value"] else str(g["value"]).replace("_", " "))
        self.unit.setAccessibleName("Unit")
        self.thumb = Thumb(state, 96)
        self.say = label("", "small", True)
        self.say.setMinimumHeight(84)
        self.ok = button("Open", main=True)
        self.ok.setDefault(True)
        self.ok.clicked.connect(self.accept)
        no = button("Cancel")
        no.setAutoDefault(False)
        no.clicked.connect(self.reject)
        self.member_box = hold(column(label("Use only rows where it is", "h3"), self.member, gap=6))
        side = hold(
            column(
                label("Date", "h3"), self.date, 6, label("Demand", "h3"), self.value, 6, label("Split by", "h3"), self.group, 4, self.member_box, 6,
                row(column(label("Name", "h3"), self.name, gap=6), column(label("Unit", "h3"), self.unit, gap=6), gap=12), 8, self.thumb, self.say, None, row(None, no, self.ok), gap=6,
            )
        )  # fmt: skip
        side.setFixedWidth(372)
        box = QHBoxLayout(self)
        box.setContentsMargins(22, 20, 22, 20)
        box.setSpacing(24)
        box.addLayout(column(label(f"{len(data):,} rows, {len(names)} columns", "h2"), self.view, gap=10), 1)
        box.addWidget(side)
        self.date.activated.connect(self.build)
        self.value.activated.connect(self._value)
        self.group.activated.connect(self._group)
        self.member.activated.connect(self.build)
        self._group()

    def _value(self) -> None:
        self.unit.setText("rows" if self.value.currentData() is None else self.value.currentText().replace("_", " "))
        self.build()

    def _group(self) -> None:
        g = self.group.currentData()
        self.member_box.setVisible(g is not None)
        self.member.clear()
        if g is not None:
            self.member.addItems([str(v) for v in self.data[g].astype("string").value_counts().index[:200]])
        self.build()

    def build(self) -> None:
        g = self.group.currentData()
        try:
            s: Series = build(self.data, self.date.currentText(), self.value.currentData(), "", "", g, self.member.currentText() if g else None)
        except DataError as e:
            self.series = None
            self.thumb.set(None)
            self._say(str(e), False)
            return
        self.series = s
        self.thumb.set(centred(s.y))
        self._say(f"{len(s):,} days, {nice_day(s.days[0])} to {nice_day(s.days[-1])}, {np.nanmean(s.y):,.0f} on an average day. " + " ".join(s.notes), True)

    def _say(self, s: str, good: bool) -> None:
        self.say.setText(s)
        self.say.setProperty("kind", "small" if good else "warn")
        self.say.style().unpolish(self.say)
        self.say.style().polish(self.say)
        self.ok.setEnabled(good)

    def result_series(self) -> Series:
        s = self.series
        g = self.group.currentData()
        s.name = (self.name.text().strip() or "Untitled") + (f", {self.member.currentText()}" if g else "")
        s.unit = self.unit.text().strip()
        return s

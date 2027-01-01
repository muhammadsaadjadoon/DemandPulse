"""The real window, driven by clicks and keys, without a screen."""

import json
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import QEventLoop, QPoint, QSettings, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from demandpulse.app import theme
from demandpulse.app.files import export_csv, export_pdf, open_study, save_study
from demandpulse.app.importer import Importer
from demandpulse.app.window import Commands, Window
from demandpulse.engine.data import DataError, read_table
from demandpulse.engine.invent import invent


def spin(ms=30):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def settle(w):
    end = time.time() + 120
    spin(40)
    while (w.jobs.now or w.inspector.timer.isActive()) and time.time() < end:
        spin(30)
    spin(40)


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    a.setStyle("Fusion")
    theme.load_fonts()
    theme.apply(a, "dark")
    return a


@pytest.fixture
def w(app, tmp_path):
    w = Window(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    w.resize(1400, 860)
    w.show()
    yield w
    w.close()


def test_from_start_to_forecast(w):
    spin(100)
    QTest.mouseClick(w.start.cards["invented"], Qt.MouseButton.LeftButton)
    settle(w)
    st = w.state.study
    assert w.stack.currentIndex() == 1 and st.best == "adaptive" and len(st.changes) == 2
    assert "Adaptive" in w.inspector.head.text()
    for i in range(5):
        QTest.mouseClick(w.tabs.button(i), Qt.MouseButton.LeftButton)
        assert w.pages.currentIndex() == i
        assert not w.grab().isNull()
    assert w.views[4].list.rowCount() == 7


def test_settings_change_the_result(w):
    w.open_sample("invented")
    settle(w)
    before = w.state.study
    QTest.mouseClick(w.inspector.ahead.group.button(1), Qt.MouseButton.LeftButton)
    settle(w)
    assert w.state.study is not before and w.state.study.plan.horizon == 14 and len(w.state.study.ahead["days"]) == 14
    w.inspector.limit.setValue(200)
    settle(w)
    assert w.state.study.limit == 9.0
    w.inspector.reset.click()
    settle(w)
    assert w.state.study.plan.horizon == 7 and w.state.study.limit == 4.5


def test_zoom_drag_and_jump(w):
    w.open_sample("invented")
    settle(w)
    c = w.views[0].chart
    whole = w.state.t1 - w.state.t0
    c.zoom(0.25)
    assert w.state.t1 - w.state.t0 == pytest.approx(whole / 4, rel=0.01)
    a = w.state.t0
    QTest.mousePress(c, Qt.MouseButton.LeftButton, pos=QPoint(500, 200))
    QTest.mouseMove(c, QPoint(400, 200))
    QTest.mouseRelease(c, Qt.MouseButton.LeftButton, pos=QPoint(400, 200))
    assert w.state.t0 > a
    QTest.mouseMove(c, QPoint(480, 210))
    spin()
    assert w.state.hover is not None and "orders" in w.read.text()
    w.state.look(0, w.state.end)
    w._jump(1)
    ch = w.state.study.changes
    assert w.state.t0 < ch[0]["change"] < w.state.t1
    w._jump(1)
    assert w.state.t0 < ch[1]["change"] < w.state.t1
    c.keyPressEvent(_key(Qt.Key.Key_Home))
    assert w.state.t0 == 0
    for _ in range(40):
        c.zoom(0.5)
    assert w.state.t1 - w.state.t0 == pytest.approx(21)


def _key(k):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QKeyEvent

    return QKeyEvent(QEvent.Type.KeyPress, k, Qt.KeyboardModifier.NoModifier)


def test_save_open_export(w, tmp_path):
    w.open_sample("invented")
    settle(w)
    p = tmp_path / "x.dpulse"
    save_study(str(p), w.state.series, w.inspector.plan)
    s, plan = open_study(str(p))
    assert np.array_equal(s.y, w.state.series.y, equal_nan=True) and plan == w.inspector.plan and s.truth
    w.open_path(str(p))
    settle(w)
    assert w.state.study and w._files() == [str(p)]
    export_csv(str(tmp_path / "f.csv"), w.state.study)
    assert list(pd.read_csv(tmp_path / "f.csv").columns)[:2] == ["date", "actual"]
    theme_before = theme.name()
    export_pdf(str(tmp_path / "r.pdf"), w.state)
    assert (tmp_path / "r.pdf").read_bytes()[:5] == b"%PDF-" and theme.name() == theme_before
    (tmp_path / "bad.dpulse").write_text(json.dumps({"app": "x"}))
    with pytest.raises(DataError):
        open_study(str(tmp_path / "bad.dpulse"))


def test_import_dialog(w, tmp_path):
    s = invent(5, "none", 2)
    p = tmp_path / "my_sales.csv"
    pd.DataFrame({"day": np.repeat(s.days, 2), "shop": ["North", "South"] * len(s), "units": np.repeat(s.y, 2), "note": "x"}).to_csv(p, index=False)
    d = Importer(w.state, str(p), read_table(p), w)
    assert (d.date.currentText(), d.value.currentText(), d.name.text()) == ("day", "units", "My sales") and d.ok.isEnabled()
    d.group.setCurrentIndex(1)
    d._group()
    assert d.result_series().name == "My sales, North" and np.array_equal(d.series.y, s.y)
    d.date.setCurrentText("note")
    d.build()
    assert not d.ok.isEnabled() and "date" in d.say.text()


def test_light_dark_and_commands(w):
    w.open_sample("invented")
    settle(w)
    w.flip()
    assert theme.name() == "light" and not w.grab().isNull()
    w.flip()
    assert theme.name() == "dark"
    c = Commands(w)
    c.field.setText("show strat")
    assert c.list.count() == 1
    c.go()
    assert w.pages.currentIndex() == 3


def test_newest_request_wins_and_stop(w):
    w.open_sample("bridge")
    w.open_sample("invented")
    settle(w)
    assert w.state.study.series.name == "Invented orders"
    w.inspector.change(learner="trees")
    spin(300)
    assert w.jobs.now
    w.stop()
    spin(50)
    assert not w.jobs.now and w.inspector.plan.learner == "ridge" and w.inspector.work.isHidden()


def test_close_study_returns_to_start(w):
    w.open_sample("invented")
    w.close_study()
    spin(80)
    assert w.stack.currentIndex() == 0 and w.state.series is None and not w.grab().isNull()

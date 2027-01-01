"""Runs a study beside the window, so that the window never freezes. Only the newest request counts."""

from __future__ import annotations

from PySide6.QtCore import QObject, QThread, Signal

from ..engine.data import DataError, Series
from ..engine.study import Cancelled, run
from ..engine.walk import Plan


class _Job(QThread):
    step = Signal(str, float)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, series: Series, plan: Plan):
        super().__init__()
        self.series, self.plan, self.stop = series, plan, False

    def run(self) -> None:
        def tell(text: str, share: float) -> None:
            if self.stop:
                raise Cancelled
            self.step.emit(text, share)

        try:
            self.done.emit(run(self.series, self.plan, tell))
        except Cancelled:
            pass
        except DataError as e:
            self.failed.emit(str(e))
        except Exception as e:  # shown to the user, never swallowed
            self.failed.emit(f"The study stopped with an unexpected error: {type(e).__name__}: {e}")


class Jobs(QObject):
    step = Signal(str, float)
    done = Signal(object)
    failed = Signal(str)
    busy = Signal(bool)

    def __init__(self):
        super().__init__()
        self.now: _Job | None = None
        self.old: list[_Job] = []

    def start(self, series: Series, plan: Plan) -> None:
        self.cancel(quiet=True)
        job = _Job(series, plan)
        self.now = job
        job.step.connect(lambda t, x: self.now is job and self.step.emit(t, x))
        job.done.connect(lambda r: self._end(job, self.done, r))
        job.failed.connect(lambda m: self._end(job, self.failed, m))
        self.busy.emit(True)
        job.start()

    def _end(self, job: _Job, signal, value) -> None:
        if self.now is not job:
            return
        self.now = None
        self._keep(job)
        self.busy.emit(False)
        signal.emit(value)

    def _keep(self, job: _Job) -> None:
        self.old = [j for j in self.old if not j.isFinished()]
        self.old.append(job)

    def cancel(self, quiet: bool = False) -> None:
        if self.now:
            self.now.stop = True
            self._keep(self.now)
            self.now = None
            if not quiet:
                self.busy.emit(False)

    def finish(self) -> None:
        self.cancel(quiet=True)
        for j in self.old:
            j.stop = True
            j.wait(8000)

"""Saving and opening studies, the forecast table, and the PDF report."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path

import numpy as np
from PySide6.QtCore import QMarginsF, QSizeF, QUrl
from PySide6.QtGui import QPageLayout, QPageSize, QPdfWriter, QTextDocument

from .. import __version__
from ..engine.data import DataError, Series
from ..engine.drift import DETECTORS
from ..engine.learn import LEARNERS
from ..engine.study import Study, describe_change, rows
from ..engine.walk import POLICIES, Plan
from . import theme as th
from .state import State, nice_day


def save_study(path: str, s: Series, plan: Plan) -> None:
    data = {
        "app": "DemandPulse", "version": __version__, "name": s.name, "unit": s.unit, "start": str(s.days[0]),
        "values": [None if not np.isfinite(v) else float(v) for v in s.y], "notes": s.notes, "truth": s.truth, "plan": plan.dict(),
    }  # fmt: skip
    Path(path).write_text(json.dumps(data), encoding="utf-8")


def open_study(path: str) -> tuple[Series, Plan]:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("app") != "DemandPulse":
            raise ValueError
        y = np.array([np.nan if v is None else float(v) for v in d["values"]])
        days = np.datetime64(d["start"], "D") + np.arange(len(y)).astype("timedelta64[D]")
        known = Plan().dict()
        return Series(str(d["name"]), str(d["unit"]), days, y, list(d["notes"]), d.get("truth")), Plan(**{k: v for k, v in d["plan"].items() if k in known})
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise DataError("This is not a study saved by DemandPulse, or the file is damaged.") from e


def export_csv(path: str, st: Study) -> None:
    table = rows(st)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)


def export_pdf(path: str, state: State) -> None:
    """A4 report in light colours. Charts are drawn for paper, not copied from the screen."""
    from .charts import Ahead, Carpet, ErrorChart, Gains, ScoreChart, Timeline, WeekShape

    st, s = state.study, state.series
    own = State()
    own.series, own.study, own.months, own.smooth = s, st, state.months, state.smooth
    own.t0, own.t1 = 0.0, float(own.end)
    own.visible = {k: k in ("static", "rolling", "adaptive") for k in POLICIES}
    doc = QTextDocument()
    n = 0

    def pic(chart, h: int, w: int = 700) -> str:
        nonlocal n
        n += 1
        doc.addResource(QTextDocument.ResourceType.ImageResource, QUrl(f"pic{n}"), chart.picture(w, h, 3))
        chart.deleteLater()
        return f'<p><img src="pic{n}" width="{w}" height="{h}"></p>'

    pct = lambda v: f"{v * 100:.1f}%"  # noqa: E731
    with th.on_paper():
        esc = html.escape
        out = [
            f"<h1>{esc(s.name)}</h1><p>{nice_day(s.days[0])} to {nice_day(s.days[-1])}, {len(s):,} days. Unit: {esc(s.unit or 'units')}.</p>",
            f"<h2>Result</h2><p><b>Use {POLICIES[st.advice]}.</b> {esc(st.advice_why)}</p>",
            pic(Timeline(own), 270),
            f"<p>{'The weekly rhythm changed ' + ('once' if len(st.changes) == 1 else f'{len(st.changes)} times') if st.changes else 'No lasting change of the weekly rhythm was found'}. "
            f"The thin band shows the days of each week, the lines are weekly averages.</p>",
            "<h2>Weekly rhythm</h2>", pic(Carpet(own), 250),
            "<p>One column per month. Orange: more than the average of that week. Blue: less.</p>",
            f"<h2 class=new>Changes</h2><p>Detector: {DETECTORS[st.plan.detector]}, alarm limit {st.limit:g}.</p>", pic(ScoreChart(own), 210),
        ]  # fmt: skip
        for i, c in enumerate(st.changes):
            d = describe_change(st, i)
            day, a, b = d["moved"][0]
            w = WeekShape(own, 170)
            w.set(d["before"], d["after"])
            out.append(
                f"<h3>Change {i + 1}: began about {nice_day(s.days[c['change']])}</h3><p>The alarm came on {nice_day(own.date(c['at']))}, {d['late']} days later. "
                f"{day}s moved from {a * 100:.0f}% to {b * 100:.0f}% of an average day.</p>{pic(w, 170, 560)}"
            )
        out.append(f"<h2 class=new>Strategies</h2><p>{st.table['static']['days']:,} test days, {st.plan.horizon} days ahead, model: {LEARNERS[st.plan.learner].lower()}.</p>" + pic(ErrorChart(own), 230))
        cells = "".join(
            f"<tr><td>{POLICIES[k]}</td><td align=right>{pct(v['wape'])}</td><td align=right>{pct(v['before']) if v.get('before') == v.get('before') and 'before' in v else ''}</td>"
            f"<td align=right>{pct(v['after']) if 'after' in v else ''}</td><td align=right>{v['mae']:,.1f}</td><td align=right>{v['mase']:.2f}</td><td align=right>{v['trained']}</td></tr>"
            for k, v in st.table.items()
        )
        out.append(
            "<table width='100%' cellpadding=5 cellspacing=0><tr><th align=left>Strategy</th><th align=right>Error</th><th align=right>Before</th><th align=right>After</th>"
            f"<th align=right>MAE</th><th align=right>MASE</th><th align=right>Trained</th></tr>{cells}</table>"
            "<p>Error: sum of all errors as a share of demand (WAPE). Before and after: the first change.</p>"
        )
        out.append("<h3>Is the difference real?</h3>" + pic(Gains(own), 200))
        out.append("<p>Diebold-Mariano test on the mean error of every forecast round, with 95% ranges and Holm's correction for four questions.</p>")
        if st.ahead["days"]:
            out.append("<h2 class=new>Forecast</h2>" + pic(Ahead(own), 250))
            body = "".join(f"<tr><td>{nice_day(np.datetime64(d))}</td><td align=right>{m:,.0f}</td><td align=right>{a:,.0f} to {b:,.0f}</td></tr>" for d, m, a, b in zip(*(st.ahead[k] for k in ("days", "mid", "low", "high")), strict=True))
            out.append(f"<table width='60%' cellpadding=4 cellspacing=0><tr><th align=left>Day</th><th align=right>Forecast</th><th align=right>80% range</th></tr>{body}</table>")
            out.append(f"<p>In the past, {st.coverage * 100:.0f}% of the days were inside the range. Public holidays and the weather are not part of the model.</p>")
        if s.notes:
            out.append("<h2>About the data</h2><ul>" + "".join(f"<li>{esc(x)}</li>" for x in s.notes) + "</ul>")
        out.append(f"<p style='color:#69727c'>Made with DemandPulse {__version__}</p>")
    doc.setDefaultStyleSheet("h1{font-size:26px} h2{font-size:18px;margin-top:20px} .new{page-break-before:always} h3{font-size:14px;margin-top:12px} p,td,th,li{font-size:12px} th{color:#4d555e;font-weight:500}")
    doc.setDefaultFont(th.font(12))
    doc.setHtml(f"<body style='color:#1b1e22'>{''.join(out)}</body>")
    pdf = QPdfWriter(path)
    pdf.setTitle(f"{s.name}, DemandPulse report")
    pdf.setResolution(96)
    pdf.setPageLayout(QPageLayout(QPageSize(QPageSize.PageSizeId.A4), QPageLayout.Orientation.Portrait, QMarginsF(12, 12, 12, 14), QPageLayout.Unit.Millimeter))
    doc.setPageSize(QSizeF(pdf.width(), pdf.height()))
    doc.print_(pdf)

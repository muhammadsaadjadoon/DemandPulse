"""The same study without a window.

python -m demandpulse.cli sales.csv --date day --value units --csv forecast.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import replace

from .engine.data import DataError, build, guess, read_table
from .engine.drift import DETECTORS
from .engine.learn import LEARNERS
from .engine.study import rows, run, suggest, to_json
from .engine.walk import POLICIES


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(prog="demandpulse", description="Compare static, rolling and adaptive forecasts of a daily series.")
    a.add_argument("file")
    a.add_argument("--date", help="date column")
    a.add_argument("--value", help="column with the demand")
    a.add_argument("--where", metavar="COLUMN=VALUE", help="use only these rows")
    a.add_argument("--horizon", type=int, choices=(7, 14, 28), default=7)
    a.add_argument("--model", choices=LEARNERS, default="ridge")
    a.add_argument("--detector", choices=DETECTORS, default="shape")
    a.add_argument("--csv", help="write every forecast to this file")
    a.add_argument("--json", help="write all results to this file")
    o = a.parse_args(argv)
    try:
        t = read_table(o.file)
        g = guess(t)
        column, _, value = (o.where or "").partition("=")
        if o.where and (not value or column not in t):
            raise DataError("--where needs COLUMN=VALUE, with a column of this file.")
        s = build(t, o.date or g["date"] or t.columns[0], o.value or g["value"], o.file, "", column or None, value or None)
        st = run(s, replace(suggest(s), horizon=o.horizon, learner=o.model, detector=o.detector))
    except DataError as e:
        print(e, file=sys.stderr)
        return 2
    for n in s.notes:
        print("Note:", n)
    print(f"\n{'Strategy':<18}{'Error':>8}{'MAE':>12}{'Trained':>9}")
    for k, v in st.table.items():
        print(f"{POLICIES[k]:<18}{v['wape']:>8.1%}{v['mae']:>12,.1f}{v['trained']:>9}")
    for i, c in enumerate(st.changes, 1):
        print(f"Change {i}: began about {st.day(c['change'])}, noticed {st.day(c['at'])}")
    print(f"\nUse {POLICIES[st.advice]}. {st.advice_why}")
    for d, m, lo, hi in zip(*(st.ahead[k] for k in ("days", "mid", "low", "high")), strict=True):
        print(f"{d}  {m:>10,.0f}   80% range {lo:,.0f} to {hi:,.0f}")
    if o.csv:
        table = rows(st)
        with open(o.csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    if o.json:
        with open(o.json, "w", encoding="utf-8") as f:
            f.write(to_json(st))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""One complete study: walk every strategy through history, compare them, and forecast what comes next."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .data import DataError, Series
from .drift import DETECTORS, LIMITS
from .learn import LEARNERS, Frame, trailing_mean
from .stats import diebold_mariano, holm, scores
from .walk import POLICIES, Plan, Trail, held_out, walk

WEEK = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
REAL = ("static", "rolling", "growing", "adaptive")


class Cancelled(Exception):
    pass


@dataclass
class Study:
    series: Series
    plan: Plan
    trails: dict[str, Trail]
    table: dict[str, dict]  # strategy -> errors over the whole test period, and before/after the first alarm
    tests: list[dict]
    rounds: np.ndarray  # first day of each forecast round
    loss: dict[str, np.ndarray]  # mean absolute error per round
    best: str  # the strategy with the smallest error
    advice: str  # the strategy to use
    advice_why: str
    low: np.ndarray
    high: np.ndarray
    coverage: float
    ahead: dict  # the forecast beyond the last day
    limit: float

    @property
    def first(self) -> int:
        return self.plan.train_days

    @property
    def changes(self) -> list[dict]:
        return self.trails["adaptive"].alarms

    def day(self, i: int) -> str:
        return str(self.series.days[0] + np.timedelta64(int(i), "D"))


def month_shapes(s: Series, width: int = 91) -> list[dict]:
    """The weekly shape in every month: how each weekday compares with the week around it."""
    with np.errstate(invalid="ignore", divide="ignore"):
        around = np.array([np.nanmean(s.y[max(0, t - 3) : t + 4]) if np.isfinite(s.y[max(0, t - 3) : t + 4]).sum() >= 5 else np.nan for t in range(len(s))])
        ratio = s.y / around
    ratio[~np.isfinite(ratio)] = np.nan
    month = s.days.astype("datetime64[M]")
    out = []
    for m in np.unique(month):
        at = np.flatnonzero(month == m)
        shape = [float(np.nanmedian(r)) if np.isfinite(r).sum() >= 2 else None for r in (ratio[at[s.weekday[at] == d]] for d in range(7))]
        good = s.y[at][np.isfinite(s.y[at])]
        out.append({"month": str(m), "at": int(at[0]), "end": int(at[-1]) + 1, "shape": shape, "mean": float(good.mean()) if len(good) else None})
    return out


def shape_between(s: Series, a: int, b: int) -> np.ndarray:
    """Average weekly shape of the days [a, b): each weekday relative to the mean of the week around it."""
    a, b = max(0, int(a)), min(len(s), int(b))
    z = np.where(np.isfinite(s.y), s.y, np.nan)
    mean = trailing_mean(z, 7)
    t = np.arange(a, b)
    centre = mean[np.clip(t + 4, 0, len(s))]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = z[t] / centre
    day = s.weekday[t]
    return np.array([np.nanmedian(r[(day == d) & np.isfinite(r)]) if ((day == d) & np.isfinite(r)).any() else np.nan for d in range(7)])


def check(s: Series, plan: Plan) -> None:
    if plan.horizon not in (7, 14, 28):
        raise DataError("The forecast can reach 7, 14 or 28 days ahead.")
    if plan.learner not in LEARNERS or plan.detector not in DETECTORS:
        raise DataError("Unknown model or detector.")
    if plan.train_days < 182:
        raise DataError("The first training period must be at least half a year.")
    if len(s) - plan.train_days < 12 * plan.horizon:
        raise DataError("Too few days are left to test on. Choose a shorter first training period.")
    if plan.window_days < 91:
        raise DataError("The rolling window must be at least 91 days.")


def suggest(s: Series) -> Plan:
    """A plan that fits the length of the series."""
    n = len(s)
    if n >= 1100:
        return Plan(train_days=730)
    if n >= 700:
        return Plan(train_days=365)
    return Plan(train_days=max(182, n - 200), window_days=182)


def run(s: Series, plan: Plan | None = None, tell: Callable[[str, float], None] | None = None) -> Study:
    plan = plan or suggest(s)
    check(s, plan)
    tell = tell or (lambda text, share: None)
    n, first, h = len(s), plan.train_days, plan.horizon
    trails = {}
    for i, k in enumerate(POLICIES):
        label = POLICIES[k]
        trails[k] = walk(s, plan, k, lambda x, i=i, label=label: tell(f"{label}: living through the history", (i + x) / (len(POLICIES) + 0.5)))
    tell("Comparing the strategies", 0.95)

    y = s.y
    test = np.arange(n) >= first
    for t in trails.values():  # every strategy is judged on exactly the same days
        test &= np.isfinite(t.p)
    test &= np.isfinite(y)
    if test.sum() < 60:
        raise DataError("Too many days are missing in the test period.")
    guess = {k: np.expm1(t.p).clip(0) for k, t in trails.items()}
    weekly = np.abs(y[7:first] - y[: first - 7])
    scale = float(np.nanmean(weekly))
    alarms = trails["adaptive"].alarms
    turn = alarms[0]["change"] if alarms else None
    table = {}
    for k in POLICIES:
        row = scores(y[test], guess[k][test], scale)
        row["trained"] = len(trails[k].trained)
        if turn is not None:
            days = np.arange(n)
            row["before"] = scores(y[test & (days < turn)], guess[k][test & (days < turn)], scale)["wape"]
            row["after"] = scores(y[test & (days >= turn)], guess[k][test & (days >= turn)], scale)["wape"]
        table[k] = row

    rounds = np.arange(first, n, h)
    loss = {k: np.full(len(rounds), np.nan) for k in POLICIES}
    for i, o in enumerate(rounds):
        at = np.arange(o, min(o + h, n))
        at = at[test[at]]
        if len(at):
            for k in POLICIES:
                loss[k][i] = np.abs(guess[k][at] - y[at]).mean()
    pairs = [("adaptive", "static"), ("rolling", "static"), ("adaptive", "rolling"), ("adaptive", "growing")]
    tests = [{"a": a, "b": b, **diebold_mariano(loss[a], loss[b])} for a, b in pairs]
    for t, p in zip(tests, holm([t["p"] for t in tests]), strict=True):
        t["p_holm"] = p
        t["share"] = t["gain"] / table[t["b"]]["mae"]

    best = min(REAL, key=lambda k: table[k]["mae"])
    # a cheaper strategy is only worth it when it is as good and saves at least half of the trainings
    close = [
        k
        for k in REAL
        if k == best
        or (table[k]["mae"] <= 1.03 * table[best]["mae"] and 2 * table[k]["trained"] <= table[best]["trained"] and diebold_mariano(loss[k], loss[best])["p"] >= 0.05)
    ]
    advice = min(close, key=lambda k: (table[k]["trained"], table[k]["mae"]))
    if advice == best:
        why = f"It has the smallest error of the four strategies ({table[best]['wape']:.1%} of demand)."
    else:
        why = (
            f"{POLICIES[best]} is ahead by only {table[advice]['wape'] - table[best]['wape']:.2%} of demand, which could be luck. "
            f"{POLICIES[advice]} gets there with {table[advice]['trained']} trainings instead of {table[best]['trained']}."
        )

    # ranges: the recent errors of the same strategy, known on the day the forecast was made
    f = Frame(s, h)
    trail = trails[advice]
    start = np.abs(held_out(f, plan, 0, first))
    err = np.abs(f.z - trail.p)
    width = np.full(n + h, np.nan)
    for o in [*rounds.tolist(), n]:
        old = np.concatenate([start, err[first:o]])
        old = old[np.isfinite(old)][-182:]
        m = len(old)
        if m >= 30:
            width[o : o + h] = np.quantile(old, min(1.0, 0.8 * (m + 1) / m))
    low, high = np.expm1(trail.p - width[:n]).clip(0), np.expm1(trail.p + width[:n])
    inside = test & np.isfinite(low)
    coverage = float(((y >= low) & (y <= high))[inside].mean()) if inside.any() else float("nan")

    tell("Forecasting the next days", 0.98)
    ahead = {"days": [], "mid": [], "low": [], "high": []}
    if np.isfinite(f.level[n]) and trail.model is not None:
        final = trail.model
        if advice in ("rolling", "growing"):  # trained once more, on everything up to the last day
            from .learn import Model

            final = Model(plan.learner).fit(f, max(0, n - plan.window_days) if advice == "rolling" else 0, n)
        p = final.predict(f, n, h)
        ahead = {
            "days": [str(s.days[-1] + np.timedelta64(i + 1, "D")) for i in range(h)],
            "mid": np.expm1(p).clip(0).tolist(),
            "low": np.expm1(p - width[n : n + h]).clip(0).tolist(),
            "high": np.expm1(p + width[n : n + h]).tolist(),
        }
    tell("Done", 1.0)
    limit = LIMITS[plan.detector] if plan.limit is None else plan.limit
    return Study(s, plan, trails, table, tests, rounds, loss, best, advice, why, low, high, coverage, ahead, limit)


def describe_change(st: Study, i: int) -> dict:
    """What changed at alarm ``i``: the weekly shape before and after, and the days that moved most."""
    c = st.changes[i]
    begin = st.changes[i - 1]["at"] if i else max(0, c["change"] - 365)
    begin = max(begin, c["change"] - 365)
    if c["change"] - begin < 28:
        begin = max(0, c["change"] - 91)
    stop = st.changes[i + 1]["change"] if i + 1 < len(st.changes) else len(st.series)
    stop = max(min(stop, c["change"] + 365), c["at"])
    before, after = shape_between(st.series, begin, c["change"]), shape_between(st.series, c["change"], stop)
    move = after - before
    order = np.argsort(-np.abs(np.nan_to_num(move)))
    return {
        "before": before,
        "after": after,
        "span": (begin, c["change"], stop),
        "moved": [(WEEK[d], float(before[d]), float(after[d])) for d in order[:2]],
        "late": c["at"] - c["change"],
    }


def rows(st: Study) -> list[dict]:
    """Every tested day, and the days ahead, as table rows."""
    out = []
    for t in range(st.first, len(st.series)):
        y = st.series.y[t]
        row = {"date": st.day(t), "actual": "" if not np.isfinite(y) else round(float(y), 2)}
        for k in POLICIES:
            p = st.trails[k].p[t]
            row[k] = round(float(np.expm1(p).clip(0)), 2) if np.isfinite(p) else ""
        for k, v in (("low", st.low[t]), ("high", st.high[t])):
            row[k] = round(float(v), 2) if np.isfinite(v) else ""
        row["used"] = st.advice
        out.append(row)
    for d, mid, low, high in zip(*(st.ahead[k] for k in ("days", "mid", "low", "high")), strict=True):
        row = dict.fromkeys(out[0], "")
        row.update(date=d, low=round(low, 2), high=round(high, 2), used=st.advice)
        row[st.advice] = round(mid, 2)
        out.append(row)
    return out


def summary(st: Study) -> dict:
    """The numbers of the study, for reports and for the command line."""
    return {
        "series": st.series.name,
        "from": st.day(0),
        "to": st.day(len(st.series) - 1),
        "days": len(st.series),
        "missing": int(np.isnan(st.series.y).sum()),
        "plan": st.plan.dict(),
        "strategies": st.table,
        "tests": st.tests,
        "changes": [{"alarm": st.day(c["at"]), "began": st.day(c["change"]), "score": c["score"]} for c in st.changes],
        "best": st.best,
        "advice": st.advice,
        "why": st.advice_why,
        "coverage": st.coverage,
        "ahead": st.ahead,
    }


def to_json(st: Study) -> str:
    return json.dumps(summary(st), indent=1, default=float)

import numpy as np
import pandas as pd
import pytest

from demandpulse.cli import main as cli
from demandpulse.engine.data import DataError, build, guess, read_table, to_dates, to_numbers
from demandpulse.engine.drift import shape_score
from demandpulse.engine.invent import invent
from demandpulse.engine.learn import Frame, trailing_mean
from demandpulse.engine.stats import diebold_mariano, holm, scores
from demandpulse.engine.study import describe_change, month_shapes, rows, run
from demandpulse.engine.walk import POLICIES, Plan, walk
from demandpulse.samples import load


def days(n, start="2021-01-01"):
    return pd.date_range(start, periods=n, freq="D")


@pytest.fixture(scope="module")
def bridge():
    return run(load("bridge"), Plan())


def test_trailing_mean_never_sees_today():
    z = np.arange(60.0)
    m = trailing_mean(z, 28)
    assert m[40] == pytest.approx(z[12:40].mean()) and np.isnan(m[27]) and len(m) == 61


@pytest.mark.parametrize("policy", list(POLICIES))
def test_no_strategy_sees_the_future(policy):
    """Everything after day 1200 is replaced by nonsense. Forecasts made before must stay the same."""
    a, b = invent(3, "sudden"), invent(3, "sudden")
    o = 730 + 7 * 67
    b.y[o:] = 1.0
    p, q = walk(a, Plan(), policy).p, walk(b, Plan(), policy).p
    assert np.array_equal(p[: o + 7], q[: o + 7], equal_nan=True) and not np.array_equal(p[o + 7 :], q[o + 7 :], equal_nan=True)


def test_change_is_found_on_the_right_day():
    near = 0
    for seed in range(3000, 3012):
        s = invent(seed, "sudden")
        alarms = walk(s, Plan(), "adaptive").alarms
        true = s.truth[0]["at"]
        near += any(abs(a["change"] - true) <= 7 and a["at"] > true for a in alarms)
    assert near >= 9, near


def test_quiet_series_stay_quiet():
    n = sum(len(walk(invent(seed, "none"), Plan(), "adaptive").alarms) for seed in range(3000, 3012))
    assert n <= 9  # 36 years; about one false alarm in ten years is expected


def test_one_odd_week_cannot_raise_the_alarm():
    e, d = np.random.default_rng(0).normal(0, 0.1, 28), np.arange(28) % 7
    e[14:21] += np.array([2, 0, 0, 0, 0, 0, 0])
    assert shape_score(e, d, 0.1) < 4.5
    assert shape_score(e + 0.3 * (d > 4), d, 0.1) > 4.5


def test_diebold_mariano_and_holm():
    rng = np.random.default_rng(1)
    b = rng.gamma(4, 1, 300)
    better = diebold_mariano(b * 0.8 + rng.normal(0, 0.1, 300), b)
    assert better["p"] < 1e-6 and better["low"] < better["gain"] < better["high"] and better["gain"] == pytest.approx(0.2 * b.mean(), rel=0.05)
    false = np.mean([diebold_mariano(rng.normal(size=150), rng.normal(size=150))["p"] < 0.05 for _ in range(600)])
    assert 0.025 < false < 0.085
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_scores_by_hand():
    r = scores(np.array([10.0, 20, np.nan, 30]), np.array([12.0, 18, 5, 33]), 7)
    assert r["mae"] == pytest.approx(7 / 3) and r["wape"] == pytest.approx(7 / 60) and r["mase"] == pytest.approx(1 / 3) and r["bias"] == pytest.approx(3 / 60)


def test_bridge_result(bridge):
    t = bridge.table
    assert bridge.best == bridge.advice == "adaptive"
    assert t["adaptive"]["wape"] < t["rolling"]["wape"] < t["static"]["wape"] < t["naive"]["wape"]
    assert any("2020-02-25" <= bridge.day(c["change"]) <= "2020-03-20" for c in bridge.changes)
    assert all(x["p_holm"] < 0.05 for x in bridge.tests if x["a"] == "adaptive")
    assert 0.74 < bridge.coverage < 0.86
    i = next(i for i, c in enumerate(bridge.changes) if bridge.day(c["change"]).startswith("2020"))
    d = describe_change(bridge, i)
    assert d["moved"][0][0] in ("Saturday", "Sunday") and d["after"][6] > 1.5 * d["before"][6]


def test_rows_match_the_table(bridge):
    r = pd.DataFrame(rows(bridge))
    past = r[r.actual != ""]
    e = (past.adaptive.astype(float) - past.actual.astype(float)).abs().sum() / past.actual.astype(float).sum()
    assert e == pytest.approx(bridge.table["adaptive"]["wape"], abs=2e-4)
    assert len(r) == len(bridge.series) - bridge.first + 7 and (r.low.iloc[-7:].astype(float) <= r.adaptive.iloc[-7:].astype(float)).all()


def test_trees_short_series_and_gaps():
    s = invent(4, "sudden", 2.4)
    s.y[100:130] = np.nan
    s.y[600:640] = np.nan
    r = run(s, Plan(train_days=364, learner="trees", every_days=91))
    assert r.table["rolling"]["days"] > 400 and np.isfinite(r.coverage) and len(r.ahead["days"]) == 7
    assert len(month_shapes(s)) in (29, 30)


def test_plan_limits():
    s = invent(1, "none", 2)
    for plan in (Plan(train_days=700), Plan(train_days=100), Plan(horizon=9), Plan(learner="x")):
        with pytest.raises(DataError):
            run(s, plan)


def test_level_uses_only_known_days():
    f = Frame(invent(1, "none", 2), 7)
    assert f.row(np.array([300]), np.array([294])).shape == (1, 15)


def test_numbers_and_dates():
    assert to_numbers(pd.Series(["1,234", "$12.50", "Rs. 90", "x", None])).tolist()[:3] == [1234, 12.5, 90]
    assert to_numbers(pd.Series(["12,5", "3,25"])).tolist() == [12.5, 3.25]
    d, note = to_dates(pd.Series(["13/02/2024", "01/03/2024"]))
    assert d.dt.month.tolist() == [2, 3] and note is None
    d, note = to_dates(pd.Series(["02/13/2024", "03/01/2024"]))
    assert d.dt.month.tolist() == [2, 3] and note is None
    assert to_dates(pd.Series(["01/02/2024", "02/03/2024"]))[1]
    assert to_dates(pd.Series([20240131, 20240201]))[0].dt.day.tolist() == [31, 1]


def test_guess_and_group(tmp_path):
    p = tmp_path / "shop.csv"
    pd.DataFrame({"order_id": range(1200), "Day": list(days(600)) * 2, "store": ["A"] * 600 + ["B"] * 600, "qty": range(1200)}).to_csv(p, index=False, sep=";")
    t = read_table(p)
    g = guess(t)
    assert (g["date"], g["value"], g["groups"]) == ("Day", "qty", ["store"])
    assert build(t, "Day", "qty", "x").y[0] == 600 and build(t, "Day", "qty", "x", "", "store", "B").y[0] == 600
    assert build(t, "Day", "qty", "x", "", "store", "A").y[5] == 5
    assert build(t.iloc[:-1], "Day", None, "x").y[[0, -1]].tolist() == [2, 1]


def test_hourly_meter_with_holes():
    h = pd.date_range("2022-01-01", periods=24 * 500, freq="h")
    v = pd.Series(np.full(len(h), 10.0))
    v[24 * 10 : 24 * 10 + 12] = np.nan
    v[24 * 20 : 24 * 21] = 0
    v[24 * 30] = 50
    s = build(pd.DataFrame({"h": h, "v": v}), "h", "v", "meter")
    assert np.isnan(s.y[10]) and np.isnan(s.y[20]) and s.y[30] == 280 and s.y[0] == 240


@pytest.mark.parametrize(
    "frame, words",
    [
        ({"d": days(100), "v": range(100)}, "420"),
        ({"d": pd.date_range("2000", periods=500, freq="W"), "v": range(500)}, "weekly"),
        ({"d": days(500), "v": [-1] + [2] * 499}, "negative"),
        ({"d": days(500), "v": [3] * 500}, "same value"),
        ({"d": ["a", "b"] * 300, "v": range(600)}, "not dates"),
        ({"d": days(500), "v": ["x"] * 500}, "numbers"),
    ],
)
def test_errors_say_what_to_do(frame, words):
    with pytest.raises(DataError, match=words):
        build(pd.DataFrame(frame), "d", "v", "x")


def test_files(tmp_path):
    t = pd.DataFrame({"d": days(450), "v": np.arange(450) % 9})
    t.to_excel(tmp_path / "a.xlsx", index=False)
    t.to_csv(tmp_path / "b.csv", index=False, encoding="utf-16")
    for n in ("a.xlsx", "b.csv"):
        assert len(build(read_table(tmp_path / n), "d", "v", "x")) == 450
    (tmp_path / "empty.csv").write_text("")
    (tmp_path / "bad.xlsx").write_text("no")
    for n in ("empty.csv", "bad.xlsx", "gone.csv", "b.pdf"):
        with pytest.raises(DataError):
            read_table(tmp_path / n)


def test_command_line(tmp_path, capsys):
    s = invent(9, "sudden", 3)
    p = tmp_path / "s.csv"
    pd.DataFrame({"date": s.days, "orders": s.y}).to_csv(p, index=False)
    assert cli([str(p), "--csv", str(tmp_path / "o.csv"), "--json", str(tmp_path / "o.json")]) == 0
    assert "Use " in capsys.readouterr().out and len(pd.read_csv(tmp_path / "o.csv")) > 300
    assert cli([str(p), "--where", "nothing=1"]) == 2

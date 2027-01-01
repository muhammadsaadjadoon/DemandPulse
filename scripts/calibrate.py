"""Sets the alarm limits on invented series, then checks them on other invented series.

python scripts/calibrate.py          # about ten minutes, writes docs/detectors.json

Step 1 uses 40 series without any change, and finds for every detector the limit that gives about one
false alarm in ten years. Step 2 uses new series, and counts what was found, how late, and what was missed.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demandpulse.engine.drift import LIMITS  # noqa: E402
from demandpulse.engine.invent import KINDS, invent  # noqa: E402
from demandpulse.engine.walk import Plan, walk  # noqa: E402

GRID = {
    "shape": [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0],
    "ph": [8, 12, 16, 20, 25, 30, 40, 60, 80],
    "adwin": [0.6, 0.8, 1.0, 1.2, 1.4, 1.7],
    "ks": [0.6, 0.8, 1.0, 1.3, 1.6, 2.0],
}
TARGET = 0.1  # false alarms per year


def quiet(job):
    kind, limit, seed = job
    s = invent(seed, "none")
    return kind, limit, len(walk(s, Plan(detector=kind, limit=limit), "adaptive").alarms), (len(s) - 730) / 365


def live(job):
    det, kind, seed = job
    s = invent(seed, kind)
    plan = Plan(detector=det)
    out = {}
    runs = {"adaptive": walk(s, plan, "adaptive")} | ({k: walk(s, plan, k) for k in ("static", "rolling", "growing")} if det == "shape" else {})
    after = np.arange(s.truth[0]["at"], len(s)) if s.truth else np.arange(730, len(s))
    for k, t in runs.items():
        out[k] = float(np.nanmean(np.abs(np.expm1(t.p[after]) - s.y[after])) / np.nanmean(s.y[after]))
    return det, kind, [a["at"] for a in runs["adaptive"].alarms], [a["change"] for a in runs["adaptive"].alarms], (s.truth or [{"at": None}])[0]["at"], len(s), out


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        if "--check" not in sys.argv:
            jobs = [(k, v, seed) for k, g in GRID.items() for v in g for seed in range(1000, 1040)]
            rate: dict = {}
            for k, v, n, years in pool.map(quiet, jobs, chunksize=8):
                r = rate.setdefault(k, {}).setdefault(v, [0, 0.0])
                r[0] += n
                r[1] += years
            for k, g in rate.items():
                print(k, "limit now", LIMITS[k], {v: round(a / y, 3) for v, (a, y) in g.items()}, flush=True)
        if "--limits" in sys.argv:
            sys.exit()
        jobs = [(d, k, seed) for d in GRID for k in KINDS for seed in range(2000, 2060)]
        rows = list(pool.map(live, jobs, chunksize=4))
    report = {"series": 60, "window": 120, "detectors": {}, "errors": {}}
    for det in GRID:
        mine = [r for r in rows if r[0] == det]
        early = sum(sum(1 for a in r[2] if r[4] is None or a <= r[4]) for r in mine)
        years = sum(((r[4] if r[4] is not None else r[5]) - 730) / 365 for r in mine)
        entry = {"false_per_year": early / years}
        for kind in ("sudden", "gradual", "level"):
            delay, where = [], []
            sub = [r for r in mine if r[1] == kind]
            for r in sub:
                hit = [(a, c) for a, c in zip(r[2], r[3], strict=True) if r[4] < a <= r[4] + 120]
                if hit:
                    delay.append(hit[0][0] - r[4])
                    where.append(abs(hit[0][1] - r[4]))
            entry[kind] = {"found": len(delay) / len(sub), "delay": float(np.median(delay)) if delay else None, "off_by": float(np.median(where)) if where else None}
        report["detectors"][det] = entry
        print(det, entry)
    for kind in KINDS:
        sub = [r[6] for r in rows if r[0] == "shape" and r[1] == kind]
        report["errors"][kind] = {k: float(np.mean([x[k] for x in sub])) for k in sub[0]}
        report["errors"][kind]["adaptive_best"] = float(np.mean([x["adaptive"] < min(x["static"], x["rolling"], x["growing"]) for x in sub]))
        print(kind, report["errors"][kind])
    (ROOT / "docs" / "detectors.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")

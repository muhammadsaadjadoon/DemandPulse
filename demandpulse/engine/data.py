"""Reading a user's table and turning it into one clean daily series."""

from __future__ import annotations

import gzip
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

MIN_DAYS = 420
MAX_BYTES = 200_000_000


class DataError(ValueError):
    """Something about the file that the user can fix. The message says how."""


@dataclass
class Series:
    """One value per calendar day. Days without a usable record are NaN."""

    name: str
    unit: str
    days: np.ndarray  # datetime64[D], no gaps
    y: np.ndarray  # float, NaN where missing
    notes: list[str] = field(default_factory=list)
    truth: list[dict] | None = None  # only for invented series: the planted changes

    def __len__(self) -> int:
        return len(self.y)

    @property
    def weekday(self) -> np.ndarray:
        """0 = Monday."""
        return (self.days.astype("datetime64[D]").astype(int) + 3) % 7


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise DataError("The file is no longer there. It may have been moved or renamed.")
    if path.stat().st_size == 0:
        raise DataError("The file is empty.")
    if path.stat().st_size > MAX_BYTES:
        raise DataError("The file is larger than 200 MB. Save the date and value columns to a smaller file first.")
    end = path.suffix.lower()
    try:
        if end in (".xlsx", ".xlsm"):
            table = pd.read_excel(path)
        elif end in (".csv", ".tsv", ".txt") or path.name.lower().endswith(".csv.gz"):
            table = _read_text(path)
        else:
            raise DataError("DemandPulse reads CSV, TSV and Excel (.xlsx) files.")
    except DataError:
        raise
    except Exception as e:
        raise DataError(f"The file could not be read as a table ({type(e).__name__}). Open it, check that it has one header row, and save it as CSV.") from e
    table.columns = [str(c).strip() for c in table.columns]
    table = table.dropna(axis=1, how="all").dropna(axis=0, how="all")
    if len(table.columns) < 2 or not len(table):
        raise DataError("The table needs at least two columns: a date and a number.")
    return table.reset_index(drop=True)


def _read_text(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding=encoding) as f:
                head = f.readline()
            sep = max(",;\t|", key=head.count)
            return pd.read_csv(path, sep=sep, encoding=encoding, low_memory=False)
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise DataError("The text encoding of this file is not supported. Save it as UTF-8 CSV.")


def to_numbers(column: pd.Series) -> pd.Series:
    """Numbers, also when they were written as 1,234 or $12.50."""
    if pd.api.types.is_bool_dtype(column):
        return column.astype(float)
    if pd.api.types.is_numeric_dtype(column):
        return column.astype(float)
    text = column.astype("string").str.strip().str.replace(r"[\s$€£₨%]|^Rs\.?", "", regex=True)
    plain = text.str.replace(",", "", regex=False)
    decimal_comma = text.str.fullmatch(r"-?\d+,\d{1,2}").fillna(False)
    if bool(decimal_comma.any()) and not bool(text.str.contains(r"\.\d", regex=True).fillna(False).any()):
        plain = text.str.replace(",", ".", regex=False)
    return pd.to_numeric(plain, errors="coerce").astype(float)


def to_dates(column: pd.Series) -> tuple[pd.Series, str | None]:
    """Dates, and a note when day and month could be mixed up."""
    if pd.api.types.is_datetime64_any_dtype(column):
        out = column
        return (out.dt.tz_localize(None) if out.dt.tz is not None else out), None
    if pd.api.types.is_numeric_dtype(column):
        whole = column.dropna()
        if len(whole) and whole.between(19000101, 21001231).all():
            return pd.to_datetime(column.astype("Int64").astype("string"), format="%Y%m%d", errors="coerce"), None
        return pd.Series(pd.NaT, index=column.index, dtype="datetime64[ns]"), None
    text = column.astype("string").str.strip()
    parts = text.str.extract(r"^(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})")
    if parts[0].notna().mean() > 0.5:
        a, b = pd.to_numeric(parts[0]), pd.to_numeric(parts[1])
        day_first = bool((a > 12).any()) or not bool((b > 12).any())
        out = pd.to_datetime(text, errors="coerce", dayfirst=day_first, format="mixed")
        unclear = not bool((a > 12).any()) and not bool((b > 12).any())
        return out, ("The dates could be read in two ways. They were read as day/month/year." if unclear else None)
    out = pd.to_datetime(text, errors="coerce", format="mixed", utc=True)
    return out.dt.tz_localize(None), None


def guess(table: pd.DataFrame) -> dict:
    """The likeliest date, value and group columns, so that most files need no setup."""
    head = table.head(3000)
    dates, numbers, groups = [], [], []
    for c in table.columns:
        col, name = head[c], c.lower()
        found, _ = to_dates(col)
        if found.notna().mean() > 0.9:
            dates.append((("date" in name) + ("time" in name) + ("day" in name), c))
            continue
        values = to_numbers(col)
        if values.notna().mean() > 0.6:
            words = ("demand", "sales", "quantity", "qty", "count", "total", "units", "orders", "value", "y", "riders", "complaints", "volume")
            is_id = name == "id" or name.endswith("_id")
            numbers.append((2 * any(w == name for w in words) + any(w in name for w in words if len(w) > 1) - 3 * is_id, c))
        elif 1 < col.nunique() <= 60:
            groups.append(c)
    pick = lambda found: max(found, key=lambda t: t[0])[1] if found else None  # noqa: E731
    return {"date": pick(dates), "value": pick(numbers), "groups": groups, "numbers": [c for _, c in numbers], "dates": [c for _, c in dates]}


def build(
    table: pd.DataFrame, date: str, value: str | None, name: str, unit: str = "", group: str | None = None, member: str | None = None
) -> Series:
    """One daily series. ``value=None`` counts rows. Hourly or per-order rows are added up per day."""
    if date not in table or (value is not None and value not in table):
        raise DataError("The chosen columns are not in this file.")
    notes: list[str] = []
    if group is not None and member is not None:
        table = table[table[group].astype("string") == str(member)]
        if not len(table):
            raise DataError(f"No rows where {group} is {member}.")
    when, unclear = to_dates(table[date])
    if unclear:
        notes.append(unclear)
    values = pd.Series(1.0, index=table.index) if value is None else to_numbers(table[value])
    bad = int(when.isna().sum())
    if bad > 0.2 * len(table):
        raise DataError(f"{bad:,} of {len(table):,} entries in “{date}” are not dates. Choose the date column.")
    if bad:
        notes.append(f"{bad:,} rows without a readable date were left out.")
    if value is not None and values.notna().mean() < 0.3:
        raise DataError(f"“{value}” holds too few numbers to forecast. Choose a column with quantities.")
    frame = pd.DataFrame({"day": when.dt.floor("D"), "v": values}).dropna(subset=["day"])
    frame = frame[(frame.day > "1900-01-01") & (frame.day < "2200-01-01")]
    if value is not None and (frame.v < 0).any():
        raise DataError(f"“{value}” has negative values. Demand cannot be below zero, so check returns or corrections in the file.")
    by_day = frame.groupby("day").v.agg(["sum", "count", "size"])
    if len(by_day) < 2:
        raise DataError("The file holds fewer than two different days.")
    gap = float(np.median(np.diff(by_day.index.values).astype("timedelta64[D]").astype(int)))
    if gap > 2:
        kind = "weekly" if gap < 11 else "monthly or sparser"
        raise DataError(f"This looks like {kind} data. DemandPulse studies the weekly rhythm, so it needs daily (or finer) records.")
    per_day = by_day["size"]
    usual = float(per_day.median())
    steady = usual >= 12 and float((per_day == usual).mean()) > 0.9
    y = by_day["sum"].where(by_day["count"] > 0)
    if steady:  # hourly meters: a day with many hours missing is not a small day
        short = (by_day["count"] < 0.8 * usual) & (by_day["count"] > 0)
        if short.any():
            y[short] = np.nan
            notes.append(f"{int(short.sum())} days with more than a fifth of their records missing are treated as missing days.")
    if usual > 1:
        notes.append(f"About {usual:,.0f} records per day were added up to daily totals.")
    days = pd.date_range(by_day.index[0], by_day.index[-1], freq="D")
    y = y.reindex(days)
    if value is None:  # a day without orders is a day with zero orders
        y = y.fillna(0.0)
    if steady and value is not None and float(y.median()) > 50:  # a meter reading 0 all day was switched off
        off = y == 0
        if off.any():
            y[off] = np.nan
            notes.append(f"{int(off.sum())} days on which the meter counted nothing at all are treated as missing days.")
    gone = int(y.isna().sum())
    if gone:
        notes.append(f"{gone} of {len(y):,} days have no usable value. They are skipped, never filled in.")
    if gone > 0.35 * len(y):
        raise DataError("More than a third of the days are missing. DemandPulse needs a mostly complete daily history.")
    if len(y) - gone < MIN_DAYS:
        raise DataError(f"The file covers {len(y) - gone:,} days. At least {MIN_DAYS} are needed: a year to learn from, and some weeks to test on.")
    if float(np.nanstd(y)) == 0:
        raise DataError("Every day has the same value, so there is nothing to forecast.")
    return Series(name, unit, days.values.astype("datetime64[D]"), y.to_numpy(float), notes)

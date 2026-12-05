"""Day-count conventions.

Every function returns an exact ``Decimal`` year fraction. Integer day counts
are computed with integer arithmetic so there is no floating-point drift; the
only rounding happens in the final division, under the module-wide decimal
context (see ``bondpricer.precision``).

Conventions implemented
-----------------------
ACT/365F      actual days / 365
ACT/360       actual days / 360
30/360 US     SIA / "bond basis" with the February end-of-month rules
30E/360       Eurobond basis (ISMA)
30/360 ISDA   ISDA 2006 4.16(f) (Feb EOM adjust only when not the maturity)
ACT/ACT ISDA  split across calendar years, each part / days-in-that-year
ACT/ACT ICMA  days / (frequency * days in reference coupon period)
"""

from __future__ import annotations

import calendar
from datetime import date
from decimal import Decimal
from enum import Enum

from .precision import D, ctx


class DayCount(str, Enum):
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360_US = "30/360US"
    THIRTY_E_360 = "30E/360"
    THIRTY_360_ISDA = "30/360ISDA"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"

    @classmethod
    def parse(cls, text: str) -> "DayCount":
        key = text.strip().upper().replace(" ", "")
        aliases = {
            "ACT/365": cls.ACT_365F,
            "ACT/365F": cls.ACT_365F,
            "ACT/365FIXED": cls.ACT_365F,
            "ACT/360": cls.ACT_360,
            "30/360": cls.THIRTY_360_US,
            "30/360US": cls.THIRTY_360_US,
            "30U/360": cls.THIRTY_360_US,
            "30E/360": cls.THIRTY_E_360,
            "30/360ISDA": cls.THIRTY_360_ISDA,
            "30E/360ISDA": cls.THIRTY_360_ISDA,
            "ACT/ACT": cls.ACT_ACT_ICMA,
            "ACT/ACT-ICMA": cls.ACT_ACT_ICMA,
            "ACT/ACTICMA": cls.ACT_ACT_ICMA,
            "ACT/ACT-ISDA": cls.ACT_ACT_ISDA,
            "ACT/ACTISDA": cls.ACT_ACT_ISDA,
        }
        try:
            return aliases[key]
        except KeyError:
            raise ValueError(f"unknown day-count convention: {text!r}") from None


def _is_last_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]


def _is_month_end(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def _thirty_360(y1: int, m1: int, d1: int, y2: int, m2: int, d2: int) -> int:
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def day_count_30_360_us(start: date, end: date) -> int:
    """SIA 30/360 (US bond basis) day count, including the February rules."""
    d1, d2 = start.day, end.day
    if _is_last_of_feb(start) and _is_last_of_feb(end):
        d2 = 30
    if _is_last_of_feb(start):
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30
    return _thirty_360(start.year, start.month, d1, end.year, end.month, d2)


def day_count_30e_360(start: date, end: date) -> int:
    d1 = min(start.day, 30)
    d2 = min(end.day, 30)
    return _thirty_360(start.year, start.month, d1, end.year, end.month, d2)


def day_count_30_360_isda(start: date, end: date, maturity: date | None = None) -> int:
    d1, d2 = start.day, end.day
    if _is_month_end(start):
        d1 = 30
    if _is_month_end(end) and not (end == maturity and end.month == 2):
        d2 = 30
    return _thirty_360(start.year, start.month, d1, end.year, end.month, d2)


def _act_act_isda(start: date, end: date) -> Decimal:
    if start == end:
        return D(0)
    sign = 1
    if end < start:
        start, end = end, start
        sign = -1
    total = D(0)
    cur = start
    while cur.year < end.year:
        nxt = date(cur.year + 1, 1, 1)
        days_in_year = 366 if calendar.isleap(cur.year) else 365
        total += D((nxt - cur).days) / D(days_in_year)
        cur = nxt
    days_in_year = 366 if calendar.isleap(end.year) else 365
    total += D((end - cur).days) / D(days_in_year)
    return total * sign


def year_fraction(
    convention: DayCount,
    start: date,
    end: date,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
    maturity: date | None = None,
) -> Decimal:
    """Year fraction between ``start`` and ``end`` under ``convention``.

    ``ref_start``/``ref_end``/``frequency`` are only used by ACT/ACT ICMA and
    describe the (regular, possibly notional) coupon period that contains
    ``start``..``end``.
    """
    with ctx():
        return _year_fraction(convention, start, end, ref_start, ref_end, frequency, maturity)


def _year_fraction(convention, start, end, ref_start, ref_end, frequency, maturity) -> Decimal:
    if convention is DayCount.ACT_365F:
        return D((end - start).days) / D(365)
    if convention is DayCount.ACT_360:
        return D((end - start).days) / D(360)
    if convention is DayCount.THIRTY_360_US:
        return D(day_count_30_360_us(start, end)) / D(360)
    if convention is DayCount.THIRTY_E_360:
        return D(day_count_30e_360(start, end)) / D(360)
    if convention is DayCount.THIRTY_360_ISDA:
        return D(day_count_30_360_isda(start, end, maturity)) / D(360)
    if convention is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(start, end)
    if convention is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or not frequency:
            raise ValueError("ACT/ACT ICMA needs ref_start, ref_end and frequency")
        ref_days = (ref_end - ref_start).days
        if ref_days <= 0:
            raise ValueError("reference period must have positive length")
        return D((end - start).days) / (D(frequency) * D(ref_days))
    raise ValueError(f"unsupported convention {convention}")  # pragma: no cover

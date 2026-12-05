"""Coupon schedule generation.

Dates are generated *backwards* from maturity, each one computed directly from
the maturity anchor (``maturity - k * step``) rather than iteratively from the
previous date. Iterating would drift (31 Jan -> 30 Apr -> 30 Jul ...) and is a
classic source of off-by-one-day cash-flow bugs.

Irregular periods are only allowed at the front (short or long first stub).
For ACT/ACT ICMA every period carries the list of *notional regular periods*
that cover it, which is what the ICMA rule needs to compute stub coupons and
accrued interest.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .calendar import BusinessDayConvention, HolidayCalendar, add_months, is_month_end


@dataclass(frozen=True)
class Period:
    accrual_start: date
    accrual_end: date  # unadjusted; also the coupon "date" used for accrual
    payment_date: date  # business-day adjusted
    references: tuple[tuple[date, date], ...]  # notional regular periods covering this one
    is_stub: bool

    @property
    def regular_units(self) -> int:
        """Number of notional regular periods spanned (1 for a regular period)."""
        return len(self.references)


def _regular_date(maturity: date, k: int, months: int, eom: bool) -> date:
    return add_months(maturity, -k * months, end_of_month=eom)


def generate_schedule(
    issue_date: date,
    maturity: date,
    frequency: int,
    *,
    first_coupon: date | None = None,
    end_of_month: bool = True,
    calendar: HolidayCalendar | None = None,
    convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING,
    long_first_stub: bool = False,
) -> list[Period]:
    """Build the coupon periods of a fixed-rate bond.

    ``frequency`` is coupons per year and must divide 12. A frequency of 0
    (zero-coupon) yields a single period from issue to maturity.
    """
    if maturity <= issue_date:
        raise ValueError("maturity must be after issue date")
    cal = calendar or HolidayCalendar()

    if frequency == 0:
        return [Period(issue_date, maturity, cal.adjust(maturity, convention), ((issue_date, maturity),), False)]
    if frequency not in (1, 2, 3, 4, 6, 12):
        raise ValueError(f"frequency must divide 12, got {frequency}")

    months = 12 // frequency
    eom = end_of_month and is_month_end(maturity)

    # Unadjusted coupon dates, newest first, strictly after the stub boundary.
    boundary = first_coupon if first_coupon is not None else issue_date
    if first_coupon is not None and not (issue_date < first_coupon <= maturity):
        raise ValueError("first_coupon must lie in (issue_date, maturity]")

    dates: list[date] = []
    k = 0
    while True:
        d = _regular_date(maturity, k, months, eom)
        if d <= boundary:
            break
        dates.append(d)
        k += 1
        if k > 12 * 200:  # 200-year guard against nonsense inputs
            raise ValueError("schedule too long")

    if first_coupon is not None:
        if d != first_coupon:
            raise ValueError(
                f"first_coupon {first_coupon} is not on the regular schedule rolled back from maturity"
            )
        dates.append(first_coupon)
    dates.reverse()  # oldest first; dates[0] is the first coupon date

    # Optionally fold a short front stub into the next period (long stub).
    if first_coupon is None and long_first_stub and len(dates) >= 2:
        first_regular_start = _regular_date(maturity, len(dates), months, eom)
        if first_regular_start < issue_date:  # there *is* a short stub
            dates = dates[1:]

    periods: list[Period] = []
    start = issue_date
    for i, end in enumerate(dates):
        if i == 0:
            refs = _notional_references(start, end, maturity, months, eom)
            is_stub = not (len(refs) == 1 and refs[0][0] == start)
        else:
            refs = ((start, end),)
            is_stub = False
        periods.append(Period(start, end, cal.adjust(end, convention), refs, is_stub))
        start = end
    return periods


def _notional_references(start: date, end: date, maturity: date, months: int, eom: bool):
    """Regular periods (rolled back from maturity) that cover ``start``..``end``."""
    # Find k such that the regular date equals ``end``.
    k = 0
    while _regular_date(maturity, k, months, eom) > end:
        k += 1
    refs = []
    ref_end = _regular_date(maturity, k, months, eom)
    while True:
        ref_start = _regular_date(maturity, k + 1, months, eom)
        refs.append((ref_start, ref_end))
        if ref_start <= start:
            break
        k += 1
        ref_end = ref_start
    refs.reverse()
    return tuple(refs)

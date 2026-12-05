"""Term sheet model and settlement-relative cash-flow construction.

Conventions (all per 100 face unless stated):

* Regular periods pay exactly ``coupon_rate / frequency``. Day counts only
  shape stub coupons, accrued interest and discount exponents. This is the
  standard fixed-rate bond convention (ICMA Rule 251, SIA).
* Accrued interest uses the ratio method:
  ``AI = coupon_of_period * yf(start, settle) / yf(start, end)``.
  That keeps 0 <= AI <= coupon and makes AI continuous inside a period.
* The fraction of the current period left to run, in regular-period units, is
  ``w = (1 - accrual_ratio) * units(current period)``. For 30/360 this is
  exactly SIA's DSC = E - A.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from functools import cached_property

from .calendar import BusinessDayConvention, HolidayCalendar
from .daycount import DayCount, year_fraction
from .precision import D, ctx
from .schedule import Period, generate_schedule


@dataclass(frozen=True)
class Bond:
    bond_id: str
    issue_date: date
    maturity: date
    coupon_rate: Decimal  # annual, as a fraction (0.0725 = 7.25%)
    frequency: int  # coupons per year; 0 = zero coupon
    day_count: DayCount
    redemption: Decimal = Decimal(100)
    first_coupon: date | None = None
    end_of_month: bool = True
    long_first_stub: bool = False
    business_day_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    calendar: HolidayCalendar = field(default_factory=HolidayCalendar)

    def __post_init__(self):
        if self.maturity <= self.issue_date:
            raise ValueError("maturity must be after issue date")
        if self.coupon_rate < 0:
            raise ValueError("coupon_rate must be non-negative")
        if self.redemption <= 0:
            raise ValueError("redemption must be positive")
        if self.frequency == 0 and self.coupon_rate != 0:
            raise ValueError("zero-coupon bond (frequency 0) must have coupon_rate 0")

    # Yield compounding frequency: coupon frequency, or annual for zeros.
    @property
    def compounding(self) -> int:
        return self.frequency or 1

    @cached_property
    def schedule(self) -> tuple[Period, ...]:
        return tuple(
            generate_schedule(
                self.issue_date,
                self.maturity,
                self.frequency,
                first_coupon=self.first_coupon,
                end_of_month=self.end_of_month,
                calendar=self.calendar,
                convention=self.business_day_convention,
                long_first_stub=self.long_first_stub,
            )
        )

    # ------------------------------------------------------------------ helpers
    def _yf(self, period: Period, a: date, b: date) -> Decimal:
        """Year fraction of a..b inside ``period`` under the bond's day count."""
        if self.day_count is DayCount.ACT_ACT_ICMA:
            # Sum over notional regular periods (handles long stubs exactly).
            f = self.compounding
            total = D(0)
            for rs, re in period.references:
                lo, hi = max(a, rs), min(b, re)
                if hi > lo:
                    total += year_fraction(self.day_count, lo, hi, ref_start=rs, ref_end=re, frequency=f)
            return total
        return year_fraction(self.day_count, a, b, maturity=self.maturity)

    def period_units(self, period: Period) -> Decimal:
        """Length of a period measured in regular coupon periods."""
        if self.frequency == 0:
            with ctx():
                return year_fraction(
                    DayCount.ACT_ACT_ISDA if self.day_count is DayCount.ACT_ACT_ICMA else self.day_count,
                    period.accrual_start,
                    period.accrual_end,
                    maturity=self.maturity,
                )
        if not period.is_stub:
            return D(1)
        with ctx():
            return self._yf(period, period.accrual_start, period.accrual_end) * self.frequency

    def coupon_amount(self, period: Period) -> Decimal:
        if self.frequency == 0:
            return D(0)
        with ctx():
            per_100 = self.coupon_rate * 100
            if not period.is_stub:
                return per_100 / self.frequency
            return per_100 * self._yf(period, period.accrual_start, period.accrual_end)

    def current_period_index(self, settlement: date) -> int:
        """Index of the period with accrual_start <= settlement < accrual_end."""
        if settlement < self.issue_date:
            raise ValueError(f"settlement {settlement} is before issue date {self.issue_date}")
        if settlement >= self.maturity:
            raise ValueError(f"settlement {settlement} is on/after maturity {self.maturity}")
        sched = self.schedule
        lo, hi = 0, len(sched) - 1
        while lo < hi:  # binary search: O(log n) per lookup
            mid = (lo + hi) // 2
            if sched[mid].accrual_end <= settlement:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def accrual_ratio(self, settlement: date) -> Decimal:
        p = self.schedule[self.current_period_index(settlement)]
        with ctx():
            full = self._yf(p, p.accrual_start, p.accrual_end)
            if full == 0:
                return D(0)
            return self._yf(p, p.accrual_start, settlement) / full

    def accrued_interest(self, settlement: date) -> Decimal:
        p = self.schedule[self.current_period_index(settlement)]
        with ctx():
            return self.coupon_amount(p) * self.accrual_ratio(settlement)

    def cash_flows(self, settlement: date) -> "CashFlows":
        """Remaining cash flows with discount exponents in regular-period units."""
        idx = self.current_period_index(settlement)
        sched = self.schedule
        with ctx():
            ratio = self.accrual_ratio(settlement)
            w = (1 - ratio) * self.period_units(sched[idx])
            amounts: list[Decimal] = []
            times: list[Decimal] = []
            dates: list[date] = []
            t = w
            for j in range(idx, len(sched)):
                p = sched[j]
                if j > idx:
                    t += self.period_units(p)
                amt = self.coupon_amount(p)
                if j == len(sched) - 1:
                    amt += self.redemption
                amounts.append(amt)
                times.append(t)
                dates.append(p.payment_date)
            accrued = self.coupon_amount(sched[idx]) * ratio
        return CashFlows(tuple(amounts), tuple(times), tuple(dates), accrued, self.compounding)


@dataclass(frozen=True)
class CashFlows:
    amounts: tuple[Decimal, ...]
    periods: tuple[Decimal, ...]  # discount exponent in compounding periods
    payment_dates: tuple[date, ...]
    accrued: Decimal
    compounding: int

    def __len__(self) -> int:
        return len(self.amounts)

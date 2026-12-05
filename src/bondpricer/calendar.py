"""Business-day calendars and date rolling."""

from __future__ import annotations

import calendar as _cal
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"

    @classmethod
    def parse(cls, text: str) -> "BusinessDayConvention":
        key = text.strip().upper().replace(" ", "_").replace("-", "_")
        aliases = {"MF": "MODIFIED_FOLLOWING", "F": "FOLLOWING", "P": "PRECEDING", "NONE": "UNADJUSTED"}
        return cls(aliases.get(key, key))


@dataclass(frozen=True)
class HolidayCalendar:
    """Weekends (Sat/Sun) plus an explicit, immutable holiday set."""

    name: str = "WEEKENDS"
    holidays: frozenset[date] = field(default_factory=frozenset)

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        if convention is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        if convention is BusinessDayConvention.PRECEDING:
            return self._roll(d, -1)
        rolled = self._roll(d, +1)
        if convention is BusinessDayConvention.MODIFIED_FOLLOWING and rolled.month != d.month:
            return self._roll(d, -1)
        return rolled

    def add_business_days(self, d: date, n: int) -> date:
        step = 1 if n >= 0 else -1
        remaining = abs(n)
        cur = d
        while remaining:
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur

    def _roll(self, d: date, step: int) -> date:
        cur = d
        # A year of consecutive holidays would be a data error, not a calendar.
        for _ in range(366):
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                return cur
        raise ValueError(f"no business day within a year of {d}")


WEEKENDS_ONLY = HolidayCalendar()


def add_months(d: date, months: int, *, end_of_month: bool = False) -> date:
    """Shift ``d`` by whole months, clamping to month end.

    With ``end_of_month=True`` the result is forced to the last day of the
    target month (used when the anchor date itself is a month end).
    """
    total = d.year * 12 + (d.month - 1) + months
    year, month = divmod(total, 12)
    month += 1
    last = _cal.monthrange(year, month)[1]
    day = last if end_of_month else min(d.day, last)
    return date(year, month, day)


def is_month_end(d: date) -> bool:
    return d.day == _cal.monthrange(d.year, d.month)[1]

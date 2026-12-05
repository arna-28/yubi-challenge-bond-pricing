from datetime import date
from decimal import Decimal

import pytest

from bondpricer.daycount import (
    DayCount,
    day_count_30_360_isda,
    day_count_30_360_us,
    day_count_30e_360,
    year_fraction,
)


def approx(x: Decimal, expected: str, tol: str = "1e-12") -> bool:
    return abs(x - Decimal(expected)) < Decimal(tol)


# ISDA "Actual/Actual" memo (1999) worked example: 1 Nov 2003 -> 1 May 2004
def test_act_act_isda_memo_example():
    yf = year_fraction(DayCount.ACT_ACT_ISDA, date(2003, 11, 1), date(2004, 5, 1))
    assert approx(yf, "0.497724380567")  # 61/365 + 121/366


def test_act_act_icma_memo_example():
    yf = year_fraction(
        DayCount.ACT_ACT_ICMA,
        date(2003, 11, 1),
        date(2004, 5, 1),
        ref_start=date(2003, 11, 1),
        ref_end=date(2004, 5, 1),
        frequency=2,
    )
    assert yf == Decimal("0.5")


def test_act_act_isda_full_leap_year_is_one():
    assert year_fraction(DayCount.ACT_ACT_ISDA, date(2024, 1, 1), date(2025, 1, 1)) == 1


def test_act_act_isda_negative_interval_is_antisymmetric():
    a, b = date(2023, 3, 1), date(2024, 9, 1)
    # copy_negate() is exact; unary minus would re-round in the *caller's* 28-digit context.
    assert year_fraction(DayCount.ACT_ACT_ISDA, a, b) == year_fraction(DayCount.ACT_ACT_ISDA, b, a).copy_negate()


def test_act_365f_and_act_360():
    s, e = date(2024, 1, 1), date(2024, 7, 1)  # 182 days (leap year)
    assert year_fraction(DayCount.ACT_365F, s, e) == Decimal(182) / Decimal(365)
    assert year_fraction(DayCount.ACT_360, s, e) == Decimal(182) / Decimal(360)


@pytest.mark.parametrize(
    "start,end,us,euro",
    [
        (date(2024, 1, 31), date(2024, 3, 31), 60, 60),
        (date(2024, 1, 30), date(2024, 3, 31), 60, 60),
        (date(2024, 1, 29), date(2024, 3, 31), 62, 61),  # D2=31 kept when D1<30 (US)
        (date(2024, 2, 29), date(2024, 8, 31), 180, 181),  # SIA Feb EOM rule
        (date(2023, 2, 28), date(2024, 2, 29), 360, 361),  # both last-of-Feb
        (date(2024, 5, 15), date(2024, 11, 15), 180, 180),
    ],
)
def test_thirty_360_variants(start, end, us, euro):
    assert day_count_30_360_us(start, end) == us
    assert day_count_30e_360(start, end) == euro


def test_30_360_isda_february_maturity_exception():
    s, e = date(2024, 8, 31), date(2025, 2, 28)
    assert day_count_30_360_isda(s, e) == 180  # Feb EOM -> 30
    assert day_count_30_360_isda(s, e, maturity=e) == 178  # not adjusted at maturity


def test_regular_30_360_period_is_exactly_half_year():
    assert year_fraction(DayCount.THIRTY_360_US, date(2025, 3, 15), date(2025, 9, 15)) == Decimal("0.5")


def test_icma_requires_reference_period():
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_ACT_ICMA, date(2024, 1, 1), date(2024, 6, 1))


@pytest.mark.parametrize("text,expected", [("act/365", DayCount.ACT_365F), ("30/360", DayCount.THIRTY_360_US),
                                           ("ACT/ACT", DayCount.ACT_ACT_ICMA), ("30E/360", DayCount.THIRTY_E_360)])
def test_parse_aliases(text, expected):
    assert DayCount.parse(text) is expected


def test_parse_unknown_raises():
    with pytest.raises(ValueError):
        DayCount.parse("BUS/252")

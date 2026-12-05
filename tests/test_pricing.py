from datetime import date
from decimal import Decimal, localcontext

import pytest

from bondpricer.bond import Bond
from bondpricer.daycount import DayCount
from bondpricer.pricing import (
    analytics_from_clean_price,
    analytics_from_yield,
    dirty_price_from_yield,
    yield_from_dirty_price,
)

TOL = Decimal("1e-20")


# --- external reference values -------------------------------------------
def test_matches_excel_price_doc_example(corp_30360):
    # Microsoft Excel PRICE() documentation: 94.63436162
    a = analytics_from_yield(corp_30360, date(2008, 2, 15), Decimal("0.065"))
    assert abs(a.clean_price - Decimal("94.63436162")) < Decimal("5e-9")


def test_matches_excel_yield_doc_example():
    # Microsoft Excel YIELD() documentation: 0.065 (6.50%), price given to 5 dp
    b = Bond("Y", date(2007, 11, 15), date(2016, 11, 15), Decimal("0.0575"), 2, DayCount.THIRTY_360_US)
    a = analytics_from_clean_price(b, date(2008, 2, 15), Decimal("95.04287"))
    assert abs(a.yield_ - Decimal("0.065")) < Decimal("1e-7")


# --- core identities --------------------------------------------------------
def test_par_bond_prices_at_par_on_coupon_date(ust_like):
    a = analytics_from_yield(ust_like, date(2026, 11, 15), ust_like.coupon_rate)
    assert abs(a.clean_price - 100) < TOL
    assert a.accrued == 0


def test_clean_plus_accrued_equals_dirty(ust_like):
    a = analytics_from_yield(ust_like, date(2026, 12, 7), Decimal("0.051"))
    assert a.clean_price + a.accrued == a.dirty_price


def test_accrued_value(ust_like):
    # 22 of 181 days of a 3.125 coupon
    acc = ust_like.accrued_interest(date(2026, 12, 7))
    assert abs(acc - Decimal("3.125") * 22 / 181) < TOL


def test_round_trip_yield_price_yield(ust_like):
    s = date(2027, 3, 3)
    for y in ("-0.01", "0", "0.0001", "0.05", "0.25", "1.5"):
        a = analytics_from_yield(ust_like, s, Decimal(y))
        b = analytics_from_clean_price(ust_like, s, a.clean_price)
        assert abs(b.yield_ - Decimal(y)) < Decimal("1e-25"), y


def test_zero_coupon_closed_form():
    z = Bond("Z", date(2024, 1, 15), date(2029, 1, 15), Decimal(0), 0, DayCount.ACT_365F)
    s = date(2026, 1, 15)
    a = analytics_from_yield(z, s, Decimal("0.04"))
    t = Decimal((date(2029, 1, 15) - s).days) / 365
    expected = Decimal(100) / (Decimal("1.04") ** t)
    assert abs(a.dirty_price - expected) < Decimal("1e-30")
    assert a.accrued == 0
    assert abs(a.macaulay_duration - t) < Decimal("1e-30")  # zero's Macaulay = maturity


def test_final_period_single_cash_flow(ust_like):
    a = analytics_from_yield(ust_like, date(2030, 2, 1), Decimal("0.05"))
    assert a.dirty_price < Decimal("103.125")
    assert 0 < a.macaulay_duration < Decimal("0.5")


# --- sensitivities match finite differences --------------------------------
def test_modified_duration_and_convexity_match_finite_difference(ust_like):
    s, y, h = date(2026, 12, 7), Decimal("0.055"), Decimal("1e-8")
    cf = ust_like.cash_flows(s)
    p0 = dirty_price_from_yield(cf, y)
    pu = dirty_price_from_yield(cf, y + h)
    pd = dirty_price_from_yield(cf, y - h)
    a = analytics_from_yield(ust_like, s, y)
    fd_dur = -(pu - pd) / (2 * h) / p0
    fd_conv = (pu - 2 * p0 + pd) / (h * h) / p0
    assert abs(fd_dur - a.modified_duration) < Decimal("1e-10")
    assert abs(fd_conv - a.convexity) < Decimal("1e-4")


def test_dv01_positive_and_scaled(ust_like):
    a = analytics_from_yield(ust_like, date(2026, 12, 7), Decimal("0.055"))
    assert a.dv01 > 0
    assert a.dv01 == a.modified_duration * a.dirty_price / 10_000


# --- input validation / edge conditions ------------------------------------
def test_settlement_before_issue_rejected(ust_like):
    with pytest.raises(ValueError):
        ust_like.cash_flows(date(2019, 1, 1))


def test_settlement_on_maturity_rejected(ust_like):
    with pytest.raises(ValueError):
        ust_like.cash_flows(ust_like.maturity)


def test_non_positive_price_rejected(ust_like):
    cf = ust_like.cash_flows(date(2026, 12, 7))
    with pytest.raises(ValueError):
        yield_from_dirty_price(cf, Decimal(0))


def test_extreme_prices_still_solve(ust_like):
    cf = ust_like.cash_flows(date(2026, 12, 7))
    for px in ("1", "5", "150", "400"):
        y = yield_from_dirty_price(cf, Decimal(px))
        assert abs(dirty_price_from_yield(cf, y) - Decimal(px)) < Decimal("1e-20")


def test_result_independent_of_caller_decimal_context(ust_like):
    s, y = date(2026, 12, 7), Decimal("0.055")
    base = analytics_from_yield(ust_like, s, y)
    with localcontext() as c:
        c.prec = 6
        other = analytics_from_yield(ust_like, s, y)
    assert base == other


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(coupon_rate=Decimal("-0.01")),
        dict(redemption=Decimal(0)),
        dict(frequency=0),  # zero frequency with non-zero coupon
    ],
)
def test_invalid_term_sheets(kwargs):
    base = dict(bond_id="B", issue_date=date(2024, 1, 1), maturity=date(2030, 1, 1),
                coupon_rate=Decimal("0.05"), frequency=2, day_count=DayCount.ACT_ACT_ICMA)
    base.update(kwargs)
    with pytest.raises(ValueError):
        Bond(**base)


def test_yield_undefined_when_no_time_left():
    """Found by Hypothesis: 30E/360, settle 30th, final coupon 31st -> 0 days remain."""
    b = Bond("E", date(2024, 1, 31), date(2025, 1, 31), Decimal("0.05"), 12, DayCount.THIRTY_E_360)
    s = date(2025, 1, 30)
    cf = b.cash_flows(s)
    assert cf.periods == (Decimal(0),)
    a = analytics_from_yield(b, s, Decimal("0.05"))  # pricing from yield still works
    assert a.dirty_price == 100 + Decimal("0.05") * 100 / 12
    assert a.macaulay_duration == 0
    with pytest.raises(ValueError, match="yield undefined"):
        analytics_from_clean_price(b, s, a.clean_price)


def test_stub_bond_prices(ust_like):
    b = Bond("STUB", date(2021, 1, 10), date(2026, 6, 15), Decimal("0.05"), 2, DayCount.ACT_ACT_ICMA)
    a = analytics_from_yield(b, date(2021, 3, 1), Decimal("0.05"))
    # inside the short stub: accrued = 2.5 * 50/182
    assert abs(a.accrued - Decimal("2.5") * 50 / 182) < TOL
    long_b = Bond("LSTUB", date(2021, 1, 10), date(2026, 6, 15), Decimal("0.05"), 2,
                  DayCount.ACT_ACT_ICMA, long_first_stub=True)
    la = analytics_from_yield(long_b, date(2021, 8, 1), Decimal("0.05"))
    # 156 days in the first notional period (full 156/182) + 47 of 183 in the second
    assert abs(la.accrued - (Decimal("2.5") * 156 / 182 + Decimal("2.5") * 47 / 183)) < TOL

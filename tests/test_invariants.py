"""Property-based invariants over randomly generated term sheets.

These are the guarantees the engine is built around; any counter-example
Hypothesis finds is a correctness bug.
"""

from datetime import timedelta
from decimal import Decimal

from hypothesis import HealthCheck, given, settings

from bondpricer.pricing import (
    analytics_from_clean_price,
    analytics_from_yield,
    dirty_price_from_yield,
)

from .strategies import bonds_and_settlements, yields

SETTINGS = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@SETTINGS
@given(bonds_and_settlements(), yields)
def test_round_trip(bs, y):
    bond, s = bs
    if all(t == 0 for t in bond.cash_flows(s).periods):
        return  # yield is undefined; covered by test_yield_undefined_when_no_time_left
    a = analytics_from_yield(bond, s, y)
    b = analytics_from_clean_price(bond, s, a.clean_price)
    assert abs(b.yield_ - y) < Decimal("1e-20")


@SETTINGS
@given(bonds_and_settlements(), yields)
def test_price_strictly_decreasing_and_convex_in_yield(bs, y):
    bond, s = bs
    cf = bond.cash_flows(s)
    if all(t == 0 for t in cf.periods):
        return  # price is flat in yield by construction
    h = Decimal("0.0001")
    pd, p0, pu = (dirty_price_from_yield(cf, y + k * h) for k in (-1, 0, 1))
    assert pd > p0 > pu
    assert pd + pu - 2 * p0 > 0


@SETTINGS
@given(bonds_and_settlements())
def test_accrued_bounded_by_period_coupon(bs):
    bond, s = bs
    p = bond.schedule[bond.current_period_index(s)]
    acc = bond.accrued_interest(s)
    assert 0 <= acc <= bond.coupon_amount(p)
    if s == p.accrual_start:
        assert acc == 0


@SETTINGS
@given(bonds_and_settlements())
def test_cash_flow_conservation(bs):
    """Undiscounted remaining flows = remaining coupons + redemption exactly."""
    bond, s = bs
    cf = bond.cash_flows(s)
    idx = bond.current_period_index(s)
    expected = sum((bond.coupon_amount(p) for p in bond.schedule[idx:]), Decimal(0)) + bond.redemption
    # equal up to summation-order rounding at the 40th significant digit
    assert abs(sum(cf.amounts, Decimal(0)) - expected) < Decimal("1e-30")
    assert all(t2 > t1 for t1, t2 in zip(cf.periods, cf.periods[1:]))  # strictly increasing
    # t == 0 is legal only for 30/360-family artefacts (30th -> 31st has 0 days)
    assert cf.periods[0] >= 0


@SETTINGS
@given(bonds_and_settlements(), yields)
def test_zero_yield_price_is_sum_of_flows(bs, _y):
    bond, s = bs
    cf = bond.cash_flows(s)
    assert dirty_price_from_yield(cf, Decimal(0)) == sum(cf.amounts, Decimal(0))


@SETTINGS
@given(bonds_and_settlements(), yields)
def test_clean_price_continuous_across_coupon_date(bs, y):
    """Dirty price drops by the coupon on the coupon date; clean price does not jump."""
    bond, s = bs
    idx = bond.current_period_index(s)
    if idx + 1 >= len(bond.schedule):
        return
    cdate = bond.schedule[idx].accrual_end
    before = analytics_from_yield(bond, cdate - timedelta(days=1), y)
    after = analytics_from_yield(bond, cdate, y)
    # one day of carry is small relative to the coupon
    assert abs(after.clean_price - before.clean_price) < Decimal("0.5") + abs(y) * Decimal("0.02") * after.dirty_price


@SETTINGS
@given(bonds_and_settlements(), yields)
def test_deterministic(bs, y):
    bond, s = bs
    assert analytics_from_yield(bond, s, y) == analytics_from_yield(bond, s, y)

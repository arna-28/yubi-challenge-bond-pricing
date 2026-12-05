import math
from datetime import date

import numpy as np
import pytest

from bondpricer import vectorized as vec
from bondpricer.bond import Bond
from bondpricer.calendar import BusinessDayConvention
from bondpricer.curve import ZeroCurve, dirty_price_on_curve, z_spread
from bondpricer.daycount import DayCount
from decimal import Decimal

CURVE = ZeroCurve(date(2026, 12, 7), (0.25, 1, 2, 5, 10, 30), (0.050, 0.048, 0.046, 0.045, 0.047, 0.049))


def test_interpolation_hits_pillars_and_is_flat_outside():
    for t, r in zip(CURVE.times, CURVE.rates):
        assert CURVE.zero_rate(t) == pytest.approx(r, abs=1e-15)
    assert CURVE.zero_rate(0.01) == CURVE.rates[0]
    assert CURVE.zero_rate(50) == CURVE.rates[-1]


def test_discount_factors_decreasing():
    ts = np.linspace(0.01, 40, 500)
    dfs = [CURVE.discount(t) for t in ts]
    assert all(b < a for a, b in zip(dfs, dfs[1:]))


def test_bad_curve_rejected():
    with pytest.raises(ValueError):
        ZeroCurve(date(2026, 1, 1), (1, 1), (0.01, 0.02))
    with pytest.raises(ValueError):
        ZeroCurve(date(2026, 1, 1), (0, 1), (0.01, 0.02))


def test_z_spread_round_trip(ust_like):
    s = date(2026, 12, 7)
    for z in (-0.01, 0.0, 0.0123, 0.2):
        dirty = dirty_price_on_curve(ust_like, s, CURVE, z)
        clean = dirty - float(ust_like.accrued_interest(s))
        assert z_spread(ust_like, s, CURVE, clean) == pytest.approx(z, abs=1e-10)


def test_flat_curve_zero_matches_annual_yield():
    """Flat cont. rate r == annually compounded yield e^r - 1 for an annual ACT/365F zero."""
    z = Bond("Z", date(2025, 12, 7), date(2031, 12, 7), Decimal(0), 0, DayCount.ACT_365F,
             business_day_convention=BusinessDayConvention.UNADJUSTED)
    flat = ZeroCurve(date(2026, 12, 7), (1.0,), (0.04,))
    from bondpricer.pricing import analytics_from_yield

    px_curve = dirty_price_on_curve(z, date(2026, 12, 7), flat)
    px_yield = analytics_from_yield(z, date(2026, 12, 7), Decimal(repr(math.exp(0.04) - 1))).dirty_price
    assert px_curve == pytest.approx(float(px_yield), abs=1e-9)


def test_vectorised_z_spread_matches_scalar(ust_like, corp_30360):
    s = date(2026, 12, 7)
    b2 = Bond("B2", date(2024, 3, 1), date(2034, 3, 1), Decimal("0.04"), 4, DayCount.THIRTY_E_360)
    bonds = [ust_like, b2]
    cleans = np.array([101.5, 97.25])
    flows = [b.cash_flows(s) for b in bonds]
    cvm = vec.CurveFlowMatrix.build(flows, [s, s], CURVE)
    zs = vec.z_spread(cvm, cleans)
    for b, c, z in zip(bonds, cleans, zs):
        assert z == pytest.approx(z_spread(b, s, CURVE, float(c)), abs=1e-10)

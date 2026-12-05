"""Zero curve, curve-based pricing and z-spread.

The curve stores continuously-compounded zero rates at pillar times (ACT/365F
years from the curve date). Interpolation is linear in ``r(t) * t``, i.e.
log-linear in discount factors, which gives piecewise-flat instantaneous
forwards: no oscillation, and forwards stay positive whenever the input
discount factors are decreasing. Extrapolation is flat in the zero rate.

Curve maths uses float64: exp/log in Decimal would cost ~50x for no material
gain at the 1e-10 price level we report.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass
from datetime import date

from .bond import Bond


@dataclass(frozen=True)
class ZeroCurve:
    curve_date: date
    times: tuple[float, ...]
    rates: tuple[float, ...]  # continuously compounded

    def __post_init__(self):
        if len(self.times) != len(self.rates) or not self.times:
            raise ValueError("times and rates must be non-empty and equal length")
        if any(t <= 0 for t in self.times):
            raise ValueError("pillar times must be positive")
        if any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise ValueError("pillar times must be strictly increasing")

    def zero_rate(self, t: float) -> float:
        ts, rs = self.times, self.rates
        if t <= ts[0]:
            return rs[0]
        if t >= ts[-1]:
            return rs[-1]
        i = bisect_left(ts, t)
        t0, t1 = ts[i - 1], ts[i]
        w = (t - t0) / (t1 - t0)
        rt = (1 - w) * rs[i - 1] * t0 + w * rs[i] * t1
        return rt / t

    def discount(self, t: float) -> float:
        return math.exp(-self.zero_rate(t) * t)

    def discount_array(self, t):
        """Vectorised ``discount`` with identical interpolation/extrapolation."""
        import numpy as np

        t = np.asarray(t, dtype=float)
        ts = np.asarray(self.times)
        rs = np.asarray(self.rates)
        rt = np.interp(t, ts, rs * ts)  # linear in r*t between pillars
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(t <= ts[0], rs[0], np.where(t >= ts[-1], rs[-1], rt / np.where(t > 0, t, 1.0)))
        return np.exp(-r * t)

    def time_of(self, d: date) -> float:
        return (d - self.curve_date).days / 365.0


def _flows(bond: Bond, settlement: date):
    cf = bond.cash_flows(settlement)
    return [float(a) for a in cf.amounts], cf.payment_dates, float(cf.accrued)


def dirty_price_on_curve(bond: Bond, settlement: date, curve: ZeroCurve, z_spread: float = 0.0) -> float:
    """PV of remaining cash flows (by payment date) discounted at curve + z (cont. comp.).

    Discounting is to the settlement date, so the curve's DF to settlement is
    divided out (forward PV).
    """
    amounts, dates, _ = _flows(bond, settlement)
    ts = curve.time_of(settlement)
    df_settle = curve.discount(ts) * math.exp(-z_spread * ts) if ts > 0 else 1.0
    pv = 0.0
    for a, d in zip(amounts, dates):
        t = curve.time_of(d)
        pv += a * curve.discount(t) * math.exp(-z_spread * t)
    return pv / df_settle


def z_spread(bond: Bond, settlement: date, curve: ZeroCurve, clean_price: float, tol: float = 1e-12) -> float:
    """Constant continuous spread over the curve that reprices ``clean_price``."""
    _, _, accrued = _flows(bond, settlement)
    target = clean_price + accrued
    if target <= 0:
        raise ValueError("price must be positive")
    lo, hi = -0.5, 0.5
    while dirty_price_on_curve(bond, settlement, curve, lo) < target:
        lo -= 0.5
        if lo < -5:
            raise RuntimeError("cannot bracket z-spread (price too high)")
    while dirty_price_on_curve(bond, settlement, curve, hi) > target:
        hi += 0.5
        if hi > 50:
            raise RuntimeError("cannot bracket z-spread (price too low)")
    # Bisection is enough: PV is monotone in z and ~50 iterations hit 1e-15.
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if dirty_price_on_curve(bond, settlement, curve, mid) > target:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)

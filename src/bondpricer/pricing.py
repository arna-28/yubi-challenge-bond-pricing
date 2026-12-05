"""Reference (Decimal, 40 significant digits) yield <-> price analytics.

Street-convention pricing with compounding at the coupon frequency ``f``::

    dirty(y) = sum_k  CF_k * (1 + y/f) ** (-t_k)

where ``t_k`` is measured in coupon periods (fractional for the current one).
This module is the source of truth; the numpy fast path in ``vectorized`` is
tested for parity against it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from .bond import Bond, CashFlows
from .precision import D, PRICE_QUANTUM, YIELD_QUANTUM, ctx

MAX_ITER = 200
YIELD_TOL = Decimal("1e-28")


class ConvergenceError(RuntimeError):
    pass


def _discount_factors(cf: CashFlows, y: Decimal) -> list[Decimal]:
    """(1+y/f)^-t_k for every flow. Integer steps reuse a running product."""
    base = 1 + y / cf.compounding
    if base <= 0:
        raise ValueError(f"yield {y} implies non-positive growth factor")
    v = 1 / base
    out: list[Decimal] = []
    prev_t = None
    prev_df = None
    for t in cf.periods:
        if prev_t is not None:
            step = t - prev_t
            if step == step.to_integral_value():
                df = prev_df * v ** int(step)
            else:
                df = v**t
        else:
            df = v**t if t != 0 else D(1)
        out.append(df)
        prev_t, prev_df = t, df
    return out


def dirty_price_from_yield(cf: CashFlows, y: Decimal) -> Decimal:
    with ctx():
        return sum((a * df for a, df in zip(cf.amounts, _discount_factors(cf, y))), D(0))


def _price_and_derivative(cf: CashFlows, y: Decimal) -> tuple[Decimal, Decimal]:
    f = cf.compounding
    base = 1 + y / f
    dfs = _discount_factors(cf, y)
    price = D(0)
    deriv = D(0)
    for a, t, df in zip(cf.amounts, cf.periods, dfs):
        pv = a * df
        price += pv
        deriv -= pv * t / (f * base)
    return price, deriv


def yield_from_dirty_price(cf: CashFlows, target: Decimal, guess: Decimal | None = None) -> Decimal:
    """Solve dirty(y) = target with Newton steps safeguarded by bisection.

    dirty(y) is strictly decreasing and convex in y on (-f, inf) for positive
    cash flows, so once a bracket is found the method always converges.
    """
    with ctx():
        target = D(target)
        if target <= 0:
            raise ValueError("price must be positive")
        if all(t == 0 for t in cf.periods):
            # e.g. 30E/360, settle on the 30th, final coupon on the 31st: zero
            # convention-days remain, so price does not depend on yield.
            raise ValueError("yield undefined: no remaining accrual time under the bond's day count")
        f = cf.compounding
        floor = -D(f) * (1 - D("1e-9"))

        # Bracket: price(lo) > target > price(hi)
        lo, hi = max(D("-0.5"), floor), D(1)
        while dirty_price_from_yield(cf, lo) < target:
            lo = (lo + floor) / 2
            if lo - floor < D("1e-12"):
                raise ConvergenceError("target price too high to bracket")
        while dirty_price_from_yield(cf, hi) > target:
            hi *= 2
            if hi > 10_000:
                raise ConvergenceError("target price too low to bracket")

        y = D(guess) if guess is not None and lo < D(guess) < hi else (lo + hi) / 2
        for _ in range(MAX_ITER):
            p, dp = _price_and_derivative(cf, y)
            diff = p - target
            if diff > 0:
                lo = y
            else:
                hi = y
            if diff == 0:
                return y
            step = diff / dp if dp != 0 else None
            nxt = y - step if step is not None else None
            if nxt is None or not (lo < nxt < hi):
                nxt = (lo + hi) / 2  # bisection fallback
            if abs(nxt - y) < YIELD_TOL:
                return nxt
            y = nxt
        raise ConvergenceError("yield solver did not converge")


@dataclass(frozen=True)
class Analytics:
    bond_id: str
    settlement: date
    yield_: Decimal
    clean_price: Decimal
    dirty_price: Decimal
    accrued: Decimal
    macaulay_duration: Decimal  # years
    modified_duration: Decimal  # years
    convexity: Decimal  # years^2
    dv01: Decimal  # price change per 1bp, per 100 face
    yield_elasticity: Decimal  # (dP/P) / (dy/y)

    def rounded(self) -> dict:
        q = lambda x, k=PRICE_QUANTUM: x.quantize(k)  # noqa: E731
        return {
            "bond_id": self.bond_id,
            "settlement": self.settlement.isoformat(),
            "yield": str(q(self.yield_, YIELD_QUANTUM)),
            "clean_price": str(q(self.clean_price)),
            "dirty_price": str(q(self.dirty_price)),
            "accrued": str(q(self.accrued)),
            "macaulay_duration": str(q(self.macaulay_duration)),
            "modified_duration": str(q(self.modified_duration)),
            "convexity": str(q(self.convexity)),
            "dv01": str(q(self.dv01)),
            "yield_elasticity": str(q(self.yield_elasticity)),
        }


def risk_measures(cf: CashFlows, y: Decimal) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """(dirty, macaulay, modified, convexity) at yield ``y``; durations in years."""
    with ctx():
        f = D(cf.compounding)
        base = 1 + y / f
        dfs = _discount_factors(cf, y)
        price = D(0)
        tw = D(0)
        cx = D(0)
        for a, t, df in zip(cf.amounts, cf.periods, dfs):
            pv = a * df
            price += pv
            tw += pv * t
            cx += pv * t * (t + 1)
        mac = tw / price / f
        mod = mac / base
        conv = cx / (price * f * f * base * base)
        return price, mac, mod, conv


def analytics_from_yield(bond: Bond, settlement: date, y) -> Analytics:
    cf = bond.cash_flows(settlement)
    y = D(y)
    with ctx():
        dirty, mac, mod, conv = risk_measures(cf, y)
        return Analytics(
            bond.bond_id,
            settlement,
            y,
            dirty - cf.accrued,
            dirty,
            cf.accrued,
            mac,
            mod,
            conv,
            mod * dirty / 10_000,
            -mod * y,
        )


def analytics_from_clean_price(bond: Bond, settlement: date, clean) -> Analytics:
    cf = bond.cash_flows(settlement)
    with ctx():
        dirty = D(clean) + cf.accrued
        y = yield_from_dirty_price(cf, dirty)
    return analytics_from_yield(bond, settlement, y)

"""float64 batch path: prices/solves thousands of bonds in one numpy pass.

Cash flows of N bonds are packed into dense ``(N, M)`` matrices padded with
zero amounts (zero amount contributes zero PV, so no explicit mask is needed in
the sums). All solvers iterate on the whole batch at once and freeze elements
that have converged.

Parity with the Decimal reference path is an enforced invariant
(``tests/test_parity.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .bond import CashFlows
from .curve import ZeroCurve

MAX_ITER = 100
TOL = 1e-14


@dataclass
class CashFlowMatrix:
    amounts: np.ndarray  # (N, M)
    periods: np.ndarray  # (N, M) exponent in compounding periods
    freq: np.ndarray  # (N,)
    accrued: np.ndarray  # (N,)

    @classmethod
    def from_cashflows(cls, flows: Sequence[CashFlows]) -> "CashFlowMatrix":
        n = len(flows)
        m = max((len(c) for c in flows), default=0)
        amounts = np.zeros((n, m))
        periods = np.zeros((n, m))
        freq = np.empty(n)
        accrued = np.empty(n)
        for i, c in enumerate(flows):
            k = len(c)
            amounts[i, :k] = [float(a) for a in c.amounts]
            periods[i, :k] = [float(t) for t in c.periods]
            freq[i] = c.compounding
            accrued[i] = float(c.accrued)
        return cls(amounts, periods, freq, accrued)


def _dfs(cfm: CashFlowMatrix, y: np.ndarray) -> np.ndarray:
    log_base = np.log1p(y / cfm.freq)
    return np.exp(-cfm.periods * log_base[:, None])


def dirty_price(cfm: CashFlowMatrix, y: np.ndarray) -> np.ndarray:
    return (cfm.amounts * _dfs(cfm, np.asarray(y, dtype=float))).sum(axis=1)


def _price_deriv(cfm: CashFlowMatrix, y: np.ndarray, rows=slice(None)):
    a, t, f = cfm.amounts[rows], cfm.periods[rows], cfm.freq[rows]
    base = 1.0 + y / f
    pv = a * np.exp(-t * np.log(base)[:, None])
    price = pv.sum(axis=1)
    deriv = -(pv * t).sum(axis=1) / (f * base)
    return price, deriv


def yield_from_dirty(cfm: CashFlowMatrix, target: np.ndarray) -> np.ndarray:
    """Vectorised safeguarded Newton (bisection fallback)."""
    target = np.asarray(target, dtype=float)
    if np.any(target <= 0):
        raise ValueError("all prices must be positive")
    n = len(target)
    floor = -cfm.freq * (1 - 1e-9)
    lo = np.maximum(-0.5, floor)
    hi = np.ones(n)

    # Widen brackets until price(lo) >= target >= price(hi) everywhere.
    for _ in range(60):
        bad = dirty_price(cfm, lo) < target
        if not bad.any():
            break
        lo[bad] = 0.5 * (lo[bad] + floor[bad])
    for _ in range(20):
        bad = dirty_price(cfm, hi) > target
        if not bad.any():
            break
        hi[bad] *= 2.0

    y = 0.5 * (lo + hi)
    active = np.arange(n)
    for _ in range(MAX_ITER):
        if active.size == 0:
            break
        ya = y[active]
        p, dp = _price_deriv(cfm, ya, active)
        diff = p - target[active]
        above = diff > 0
        lo[active[above]] = ya[above]
        hi[active[~above]] = ya[~above]
        with np.errstate(divide="ignore", invalid="ignore"):
            nxt = ya - diff / dp
        l, h = lo[active], hi[active]
        outside = ~((nxt > l) & (nxt < h)) | ~np.isfinite(nxt)
        nxt[outside] = 0.5 * (l[outside] + h[outside])
        done = (np.abs(nxt - ya) < TOL) | (diff == 0)
        y[active] = np.where(diff == 0, ya, nxt)
        active = active[~done]
    if active.size:
        raise RuntimeError(f"{active.size} yields failed to converge")
    return y


def risk(cfm: CashFlowMatrix, y: np.ndarray):
    """Return dirty, macaulay (yrs), modified (yrs), convexity (yrs^2)."""
    y = np.asarray(y, dtype=float)
    f = cfm.freq
    base = 1.0 + y / f
    pv = cfm.amounts * _dfs(cfm, y)
    price = pv.sum(axis=1)
    tw = (pv * cfm.periods).sum(axis=1)
    cx = (pv * cfm.periods * (cfm.periods + 1)).sum(axis=1)
    mac = tw / price / f
    mod = mac / base
    conv = cx / (price * f * f * base * base)
    return price, mac, mod, conv


# ------------------------------------------------------------------ z-spread
@dataclass
class CurveFlowMatrix:
    amounts: np.ndarray  # (N, M)
    tau: np.ndarray  # (N, M) payment time from curve date, years
    curve_df: np.ndarray  # (N, M)
    t_settle: np.ndarray  # (N,)
    df_settle: np.ndarray  # (N,)
    accrued: np.ndarray

    @classmethod
    def build(cls, flows: Sequence[CashFlows], settlements, curve: ZeroCurve) -> "CurveFlowMatrix":
        n = len(flows)
        m = max((len(c) for c in flows), default=0)
        amounts = np.zeros((n, m))
        tau = np.zeros((n, m))
        cdf = np.zeros((n, m))
        ts = np.empty(n)
        dfs = np.empty(n)
        acc = np.empty(n)
        for i, (c, s) in enumerate(zip(flows, settlements)):
            k = len(c)
            amounts[i, :k] = [float(a) for a in c.amounts]
            tt = [curve.time_of(d) for d in c.payment_dates]
            tau[i, :k] = tt
            cdf[i, :k] = [curve.discount(t) for t in tt]
            ts[i] = curve.time_of(s)
            dfs[i] = curve.discount(ts[i]) if ts[i] > 0 else 1.0
            acc[i] = float(c.accrued)
        return cls(amounts, tau, cdf, ts, dfs, acc)

    def dirty(self, z: np.ndarray) -> np.ndarray:
        pv = (self.amounts * self.curve_df * np.exp(-z[:, None] * self.tau)).sum(axis=1)
        return pv / (self.df_settle * np.exp(-z * self.t_settle))


def z_spread(cvm: CurveFlowMatrix, clean: np.ndarray, iters: int = 80) -> np.ndarray:
    target = np.asarray(clean, dtype=float) + cvm.accrued
    n = len(target)
    lo = np.full(n, -0.5)
    hi = np.full(n, 0.5)
    for _ in range(20):
        bad = cvm.dirty(lo) < target
        if not bad.any():
            break
        lo[bad] -= 0.5
    for _ in range(100):
        bad = cvm.dirty(hi) > target
        if not bad.any():
            break
        hi[bad] += 0.5
    for _ in range(iters):  # 80 halvings of a width-1 bracket -> < 1e-24
        mid = 0.5 * (lo + hi)
        above = cvm.dirty(mid) > target
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    return 0.5 * (lo + hi)

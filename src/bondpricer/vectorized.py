"""float64 batch path: prices/solves thousands of bonds in one numpy pass.

Layout
------
Cash flows are packed into dense ``(N, W)`` matrices padded with zero
amounts (a zero amount contributes zero PV, so the sums need no mask).

Padding is the main cost driver: one 30y monthly bond is 360 columns wide,
while a 5y semi-annual is 10. Rows are therefore *bucketed by width* (powers
of two) and each bucket is solved separately, so work is proportional to the
real number of cash flows rather than ``N * max_width``.

All solvers iterate on the whole bucket at once and freeze rows that have
converged. Parity with the Decimal reference path is an enforced invariant
(``tests/test_parity.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np

from .bond import CashFlows
from .curve import ZeroCurve

MAX_ITER = 100
TOL = 1e-14


@dataclass
class CashFlowMatrix:
    amounts: np.ndarray  # (N, W)
    periods: np.ndarray  # (N, W) exponent in compounding periods
    freq: np.ndarray  # (N,)
    accrued: np.ndarray  # (N,)

    @classmethod
    def from_cashflows(cls, flows: Sequence[CashFlows], width: int | None = None) -> "CashFlowMatrix":
        n = len(flows)
        m = width if width is not None else max((len(c) for c in flows), default=0)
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

    def take(self, rows: np.ndarray) -> "CashFlowMatrix":
        return CashFlowMatrix(self.amounts[rows], self.periods[rows], self.freq[rows], self.accrued[rows])


def width_buckets(lengths) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (width, row indices), grouping rows whose length fits in 2^k columns."""
    lengths = np.asarray(lengths)
    widths = np.maximum(1, 2 ** np.ceil(np.log2(np.maximum(lengths, 1)))).astype(int)
    for w in np.unique(widths):
        yield int(w), np.flatnonzero(widths == w)


def _dfs(cfm: CashFlowMatrix, y: np.ndarray) -> np.ndarray:
    log_base = np.log1p(y / cfm.freq)
    return np.exp(-cfm.periods * log_base[:, None])


def dirty_price(cfm: CashFlowMatrix, y: np.ndarray) -> np.ndarray:
    return (cfm.amounts * _dfs(cfm, np.asarray(y, dtype=float))).sum(axis=1)


def _price_deriv(cfm: CashFlowMatrix, y: np.ndarray, rows):
    a, t, f = cfm.amounts[rows], cfm.periods[rows], cfm.freq[rows]
    base = 1.0 + y / f
    pv = a * np.exp(-t * np.log(base)[:, None])
    price = pv.sum(axis=1)
    deriv = -(pv * t).sum(axis=1) / (f * base)
    return price, deriv


def yield_from_dirty(cfm: CashFlowMatrix, target: np.ndarray, strict: bool = True) -> np.ndarray:
    """Vectorised safeguarded Newton (bisection fallback).

    With ``strict=False`` rows that fail to bracket or converge come back as
    NaN so the caller can route them to the Decimal solver.
    """
    target = np.asarray(target, dtype=float)
    if np.any(target <= 0):
        raise ValueError("all prices must be positive")
    n = len(target)
    floor = -cfm.freq * (1 - 1e-9)
    lo = np.maximum(-0.5, floor)
    hi = np.ones(n)

    with np.errstate(over="ignore", invalid="ignore"):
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
        unbracketed = (dirty_price(cfm, lo) < target) | (dirty_price(cfm, hi) > target)

    y = 0.5 * (lo + hi)
    active = np.flatnonzero(~unbracketed)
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

    failed = unbracketed.copy()
    failed[active] = True
    if failed.any():
        if strict:
            raise RuntimeError(f"{int(failed.sum())} yields failed to bracket/converge")
        y[failed] = np.nan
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
    with np.errstate(invalid="ignore", divide="ignore"):
        mac = tw / price / f
        mod = mac / base
        conv = cx / (price * f * f * base * base)
    return price, mac, mod, conv


# ------------------------------------------------------------------ z-spread
@dataclass
class CurveFlowMatrix:
    """Curve-discounted flows, pre-forwarded to settlement.

    dirty(z) = sum_k W_k * exp(-z * dt_k), with W_k = CF_k * DF(tau_k) / DF(t_settle)
    and dt_k = tau_k - t_settle, so each solver iteration is one exp + one sum.
    """

    weights: np.ndarray  # (N, W)
    dt: np.ndarray  # (N, W)
    accrued: np.ndarray  # (N,)

    @classmethod
    def build(cls, flows: Sequence[CashFlows], settlements, curve: ZeroCurve, width: int | None = None):
        n = len(flows)
        m = width if width is not None else max((len(c) for c in flows), default=0)
        amounts = np.zeros((n, m))
        tau = np.zeros((n, m))
        ts = np.empty(n)
        acc = np.empty(n)
        for i, (c, s) in enumerate(zip(flows, settlements)):
            k = len(c)
            amounts[i, :k] = [float(a) for a in c.amounts]
            tau[i, :k] = [(d - curve.curve_date).days / 365.0 for d in c.payment_dates]
            ts[i] = (s - curve.curve_date).days / 365.0
            acc[i] = float(c.accrued)
        df = curve.discount_array(tau)
        df_s = np.where(ts > 0, curve.discount_array(ts), 1.0)
        return cls(amounts * df / df_s[:, None], tau - ts[:, None], acc)

    def take(self, rows: np.ndarray) -> "CurveFlowMatrix":
        return CurveFlowMatrix(self.weights[rows], self.dt[rows], self.accrued[rows])

    def dirty(self, z: np.ndarray) -> np.ndarray:
        return (self.weights * np.exp(-z[:, None] * self.dt)).sum(axis=1)

    def dirty_and_deriv(self, z: np.ndarray):
        pv = self.weights * np.exp(-z[:, None] * self.dt)
        return pv.sum(axis=1), -(pv * self.dt).sum(axis=1)


def z_spread(cvm: CurveFlowMatrix, clean: np.ndarray, tol: float = 1e-13) -> np.ndarray:
    """Vectorised safeguarded Newton for the z-spread (NaN where unsolvable)."""
    target = np.asarray(clean, dtype=float) + cvm.accrued
    n = len(target)
    lo = np.full(n, -0.5)
    hi = np.full(n, 0.5)
    with np.errstate(over="ignore", invalid="ignore"):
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
        unbracketed = (cvm.dirty(lo) < target) | (cvm.dirty(hi) > target)

    z = np.clip(np.zeros(n), lo, hi)
    active = np.flatnonzero(~unbracketed)
    for _ in range(MAX_ITER):
        if active.size == 0:
            break
        sub = cvm.take(active)
        za = z[active]
        p, dp = sub.dirty_and_deriv(za)
        diff = p - target[active]
        above = diff > 0
        lo[active[above]] = za[above]
        hi[active[~above]] = za[~above]
        with np.errstate(divide="ignore", invalid="ignore"):
            nxt = za - diff / dp
        l, h = lo[active], hi[active]
        outside = ~((nxt > l) & (nxt < h)) | ~np.isfinite(nxt)
        nxt[outside] = 0.5 * (l[outside] + h[outside])
        done = (np.abs(nxt - za) < tol) | (diff == 0)
        z[active] = np.where(diff == 0, za, nxt)
        active = active[~done]
    z[unbracketed] = np.nan
    z[active] = np.nan
    return z

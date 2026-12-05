"""Batch pricing engine: CSV in, analytics out.

Pipeline::

    parse rows -> dedupe term sheets -> cash flows (cached per bond+settle)
      -> fast path (numpy, whole batch)  or  reference path (Decimal, per row)
      -> analytics rows (+ z-spread when a curve is supplied)

Bad rows never abort the batch: they are rejected with a reason so one
malformed quote cannot take down a pricing run.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np

from . import vectorized as vec
from .bond import Bond, CashFlows
from .calendar import BusinessDayConvention
from .curve import ZeroCurve
from .daycount import DayCount
from .pricing import analytics_from_clean_price, analytics_from_yield, yield_from_dirty_price

QUOTE_TYPES = ("YIELD", "CLEAN_PRICE")

OUTPUT_FIELDS = [
    "bond_id",
    "settlement",
    "yield",
    "clean_price",
    "dirty_price",
    "accrued",
    "macaulay_duration",
    "modified_duration",
    "convexity",
    "dv01",
    "yield_elasticity",
    "z_spread_bp",
]


@dataclass(frozen=True)
class Quote:
    row: int
    bond: Bond
    settlement: date
    quote_type: str
    value: Decimal


@dataclass
class BatchResult:
    rows: list[dict]
    rejected: list[dict]
    timings: dict = field(default_factory=dict)


def _parse_bool(text: str, default: bool) -> bool:
    if text is None or text.strip() == "":
        return default
    return text.strip().lower() in ("1", "true", "y", "yes")


def _opt_date(text: str | None) -> date | None:
    return date.fromisoformat(text.strip()) if text and text.strip() else None


def parse_quotes(path: str | Path) -> tuple[list[Quote], list[dict]]:
    quotes: list[Quote] = []
    rejected: list[dict] = []
    bonds: dict[str, Bond] = {}
    with open(path, newline="") as fh:
        for i, rec in enumerate(csv.DictReader(fh), start=2):  # row 1 is the header
            try:
                bond = Bond(
                    bond_id=rec["bond_id"].strip(),
                    issue_date=date.fromisoformat(rec["issue_date"].strip()),
                    maturity=date.fromisoformat(rec["maturity"].strip()),
                    coupon_rate=Decimal(rec["coupon_rate"].strip()),
                    frequency=int(rec["frequency"]),
                    day_count=DayCount.parse(rec["day_count"]),
                    redemption=Decimal(rec.get("redemption") or "100"),
                    first_coupon=_opt_date(rec.get("first_coupon")),
                    end_of_month=_parse_bool(rec.get("eom"), True),
                    business_day_convention=BusinessDayConvention.parse(rec.get("bdc") or "FOLLOWING"),
                )
                prev = bonds.setdefault(bond.bond_id, bond)
                if prev != bond:
                    raise ValueError(f"conflicting term sheet for bond_id {bond.bond_id}")
                qt = rec["quote_type"].strip().upper()
                if qt not in QUOTE_TYPES:
                    raise ValueError(f"quote_type must be one of {QUOTE_TYPES}")
                value = Decimal(rec["quote"].strip())
                if not value.is_finite():
                    raise ValueError("quote must be finite")
                if qt == "CLEAN_PRICE" and value <= 0:
                    raise ValueError("clean price must be positive")
                if qt == "YIELD" and value <= -bond.compounding:
                    raise ValueError("yield must exceed -compounding frequency")
                settle = date.fromisoformat(rec["settlement"].strip())
                prev.current_period_index(settle)  # validates settlement window
                quotes.append(Quote(i, prev, settle, qt, value))
            except (KeyError, ValueError, InvalidOperation, TypeError) as exc:
                rejected.append({"row": i, "bond_id": (rec.get("bond_id") or "").strip(), "error": str(exc)})
    return quotes, rejected


def load_curve(path: str | Path, curve_date: date) -> ZeroCurve:
    times, rates = [], []
    with open(path, newline="") as fh:
        for rec in csv.DictReader(fh):
            times.append(float(rec["tenor_years"]))
            rates.append(float(rec["zero_rate"]))
    return ZeroCurve(curve_date, tuple(times), tuple(rates))


class CashFlowCache:
    """Memoises settlement-relative cash flows: quotes repeat bonds heavily.

    ``index`` returns a dense integer id per unique (bond, settlement) so the
    fast path can build one matrix row per *unique* bond and gather quotes
    from it, instead of converting Decimal flows to floats once per quote.
    """

    def __init__(self):
        self._ids: dict[tuple[str, date], int] = {}
        self.flows: list[CashFlows] = []
        self.settlements: list[date] = []
        self.hits = 0
        self.misses = 0

    def index(self, bond: Bond, settle: date) -> int:
        key = (bond.bond_id, settle)
        i = self._ids.get(key)
        if i is None:
            self.misses += 1
            i = len(self.flows)
            self.flows.append(bond.cash_flows(settle))
            self.settlements.append(settle)
            self._ids[key] = i
        else:
            self.hits += 1
        return i

    def get(self, bond: Bond, settle: date) -> CashFlows:
        return self.flows[self.index(bond, settle)]


def _fmt(x: float, nd: int = 10) -> str:
    return f"{x:.{nd}f}"


NO_TIME_LEFT = "yield undefined: no remaining accrual time under the bond's day count"


def _reference_batch(quotes: list[Quote], t0: float) -> BatchResult:
    rows, rejected = [], []
    for q in quotes:
        try:
            a = (
                analytics_from_yield(q.bond, q.settlement, q.value)
                if q.quote_type == "YIELD"
                else analytics_from_clean_price(q.bond, q.settlement, q.value)
            )
            rows.append({"row": q.row, **a.rounded()})
        except Exception as exc:  # noqa: BLE001 - report and continue
            rejected.append({"row": q.row, "bond_id": q.bond.bond_id, "error": str(exc)})
    return BatchResult(rows, rejected, {"total_s": time.perf_counter() - t0})


def price_batch(quotes: list[Quote], *, mode: str = "fast", curve: ZeroCurve | None = None) -> BatchResult:
    t0 = time.perf_counter()
    if mode == "reference":
        return _reference_batch(quotes, t0)
    if mode != "fast":
        raise ValueError("mode must be 'fast' or 'reference'")

    rejected: list[dict] = []
    cache = CashFlowCache()
    uidx_all = [cache.index(q.bond, q.settlement) for q in quotes]
    no_time = [all(t == 0 for t in cf.periods) for cf in cache.flows]

    keep = []
    for q, u in zip(quotes, uidx_all):
        if q.quote_type == "CLEAN_PRICE" and no_time[u]:
            rejected.append({"row": q.row, "bond_id": q.bond.bond_id, "error": NO_TIME_LEFT})
        else:
            keep.append((q, u))
    quotes = [q for q, _ in keep]
    n = len(quotes)
    if n == 0:
        return BatchResult([], rejected, {"total_s": time.perf_counter() - t0})
    uidx = np.fromiter((u for _, u in keep), dtype=np.int64, count=n)
    is_yield = np.fromiter((q.quote_type == "YIELD" for q in quotes), dtype=bool, count=n)
    vals = np.fromiter((float(q.value) for q in quotes), dtype=float, count=n)
    t1 = time.perf_counter()

    y = np.empty(n)
    dirty, mac, mod, conv, acc = (np.empty(n) for _ in range(5))
    zs = np.full(n, np.nan)
    ulen = np.array([len(cf) for cf in cache.flows])
    fallback = 0
    good = np.ones(n, dtype=bool)
    t_z = 0.0

    for width, ubucket in vec.width_buckets(ulen):
        # quote rows whose unique flows fall in this width bucket
        pos = np.full(len(cache.flows), -1)
        pos[ubucket] = np.arange(ubucket.size)
        rows = np.flatnonzero(pos[uidx] >= 0)
        if rows.size == 0:
            continue
        local = pos[uidx[rows]]
        ucfm = vec.CashFlowMatrix.from_cashflows([cache.flows[i] for i in ubucket], width)
        cfm = ucfm.take(local)

        yb = np.where(is_yield[rows], vals[rows], np.nan)
        px = np.flatnonzero(~is_yield[rows])
        if px.size:
            sub = cfm.take(px)
            yb[px] = vec.yield_from_dirty(sub, vals[rows][px] + sub.accrued, strict=False)
        # Anything the float path could not solve falls back to the Decimal solver.
        for j in np.flatnonzero(~np.isfinite(yb)):
            q = quotes[rows[j]]
            cf = cache.flows[uidx[rows[j]]]
            try:
                yb[j] = float(yield_from_dirty_price(cf, q.value + cf.accrued))
                fallback += 1
            except Exception as exc:  # noqa: BLE001
                good[rows[j]] = False
                yb[j] = 0.0
                rejected.append({"row": q.row, "bond_id": q.bond.bond_id, "error": f"yield solve failed: {exc}"})
        y[rows] = yb
        d, m1, m2, c = vec.risk(cfm, yb)
        dirty[rows], mac[rows], mod[rows], conv[rows], acc[rows] = d, m1, m2, c, cfm.accrued

        if curve is not None:
            tz = time.perf_counter()
            ucvm = vec.CurveFlowMatrix.build(
                [cache.flows[i] for i in ubucket], [cache.settlements[i] for i in ubucket], curve, width
            )
            zs[rows] = vec.z_spread(ucvm.take(local), d - cfm.accrued)
            t_z += time.perf_counter() - tz
    t2 = time.perf_counter()

    out = []
    for i, q in enumerate(quotes):
        if not good[i]:
            continue
        out.append(
            {
                "row": q.row,
                "bond_id": q.bond.bond_id,
                "settlement": q.settlement.isoformat(),
                "yield": _fmt(y[i], 12),
                "clean_price": _fmt(dirty[i] - acc[i]),
                "dirty_price": _fmt(dirty[i]),
                "accrued": _fmt(acc[i]),
                "macaulay_duration": _fmt(mac[i]),
                "modified_duration": _fmt(mod[i]),
                "convexity": _fmt(conv[i]),
                "dv01": _fmt(mod[i] * dirty[i] / 1e4),
                "yield_elasticity": _fmt(-mod[i] * y[i]),
                "z_spread_bp": _fmt(zs[i] * 1e4, 6) if np.isfinite(zs[i]) else "",
            }
        )
    t3 = time.perf_counter()
    timings = {
        "cashflows_s": t1 - t0,
        "solve_risk_s": (t2 - t1) - t_z,
        "zspread_s": t_z,
        "format_s": t3 - t2,
        "total_s": t3 - t0,
        "cache_hits": cache.hits,
        "cache_misses": cache.misses,
        "decimal_fallbacks": fallback,
    }
    return BatchResult(out, rejected, timings)


def write_rows(path: str | Path, rows: list[dict], fields: list[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

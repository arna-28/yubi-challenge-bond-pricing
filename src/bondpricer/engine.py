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
from .pricing import analytics_from_clean_price, analytics_from_yield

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
    """Memoises settlement-relative cash flows: quotes repeat bonds heavily."""

    def __init__(self):
        self._store: dict[tuple[str, date], CashFlows] = {}
        self.hits = 0
        self.misses = 0

    def get(self, bond: Bond, settle: date) -> CashFlows:
        key = (bond.bond_id, settle)
        cf = self._store.get(key)
        if cf is None:
            self.misses += 1
            cf = bond.cash_flows(settle)
            self._store[key] = cf
        else:
            self.hits += 1
        return cf


def _fmt(x: float, nd: int = 10) -> str:
    return f"{x:.{nd}f}"


def price_batch(quotes: list[Quote], *, mode: str = "fast", curve: ZeroCurve | None = None) -> BatchResult:
    t0 = time.perf_counter()
    rejected: list[dict] = []
    if mode == "reference":
        rows = []
        for q in quotes:
            try:
                a = (
                    analytics_from_yield(q.bond, q.settlement, q.value)
                    if q.quote_type == "YIELD"
                    else analytics_from_clean_price(q.bond, q.settlement, q.value)
                )
                rows.append(a.rounded())
            except Exception as exc:  # noqa: BLE001 - report and continue
                rejected.append({"row": q.row, "bond_id": q.bond.bond_id, "error": str(exc)})
        return BatchResult(rows, rejected, {"total_s": time.perf_counter() - t0})

    if mode != "fast":
        raise ValueError("mode must be 'fast' or 'reference'")

    cache = CashFlowCache()
    flows = [cache.get(q.bond, q.settlement) for q in quotes]
    keep = []
    for q, cf in zip(quotes, flows):
        if q.quote_type == "CLEAN_PRICE" and all(t == 0 for t in cf.periods):
            rejected.append({"row": q.row, "bond_id": q.bond.bond_id,
                             "error": "yield undefined: no remaining accrual time under the bond's day count"})
        else:
            keep.append((q, cf))
    quotes = [q for q, _ in keep]
    flows = [cf for _, cf in keep]
    if not quotes:
        return BatchResult([], rejected, {"total_s": time.perf_counter() - t0})
    t1 = time.perf_counter()
    cfm = vec.CashFlowMatrix.from_cashflows(flows)
    is_yield = np.array([q.quote_type == "YIELD" for q in quotes], dtype=bool)
    vals = np.array([float(q.value) for q in quotes])
    y = np.empty(len(quotes))
    y[is_yield] = vals[is_yield]
    px_idx = np.flatnonzero(~is_yield)
    if px_idx.size:
        sub = vec.CashFlowMatrix(cfm.amounts[px_idx], cfm.periods[px_idx], cfm.freq[px_idx], cfm.accrued[px_idx])
        y[px_idx] = vec.yield_from_dirty(sub, vals[px_idx] + cfm.accrued[px_idx])
    dirty, mac, mod, conv = vec.risk(cfm, y)
    t2 = time.perf_counter()

    zs = None
    if curve is not None:
        cvm = vec.CurveFlowMatrix.build(flows, [q.settlement for q in quotes], curve)
        zs = vec.z_spread(cvm, dirty - cfm.accrued)
    t3 = time.perf_counter()

    rows = []
    for i, q in enumerate(quotes):
        rows.append(
            {
                "bond_id": q.bond.bond_id,
                "settlement": q.settlement.isoformat(),
                "yield": _fmt(y[i], 12),
                "clean_price": _fmt(dirty[i] - cfm.accrued[i]),
                "dirty_price": _fmt(dirty[i]),
                "accrued": _fmt(cfm.accrued[i]),
                "macaulay_duration": _fmt(mac[i]),
                "modified_duration": _fmt(mod[i]),
                "convexity": _fmt(conv[i]),
                "dv01": _fmt(mod[i] * dirty[i] / 1e4),
                "yield_elasticity": _fmt(-mod[i] * y[i]),
                "z_spread_bp": _fmt(zs[i] * 1e4, 6) if zs is not None else "",
            }
        )
    t4 = time.perf_counter()
    timings = {
        "cashflows_s": t1 - t0,
        "solve_risk_s": t2 - t1,
        "zspread_s": t3 - t2,
        "format_s": t4 - t3,
        "total_s": t4 - t0,
        "cache_hits": cache.hits,
        "cache_misses": cache.misses,
    }
    return BatchResult(rows, rejected, timings)


def write_rows(path: str | Path, rows: list[dict], fields: list[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

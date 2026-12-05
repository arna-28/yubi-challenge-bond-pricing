"""Benchmarks: batch throughput, single-quote latency, and fast/reference parity."""

from __future__ import annotations

import platform
import statistics
import tempfile
import time

import numpy as np

from .datagen import SETTLEMENT, write_dataset
from .engine import load_curve, parse_quotes, price_batch
from .pricing import analytics_from_clean_price, analytics_from_yield


def _pct(xs, p):
    return float(np.percentile(np.asarray(xs), p))


def run(n_quotes: int = 100_000, n_bonds: int = 5_000, seed: int = 7, ref_sample: int = 500) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        qpath, cpath = write_dataset(tmp, n_bonds, n_quotes, seed)
        t = time.perf_counter()
        quotes, rejected = parse_quotes(qpath)
        parse_s = time.perf_counter() - t
        curve = load_curve(cpath, SETTLEMENT)

    # Cold run (fresh cache), then warm run of the solve/risk kernel alone.
    fast = price_batch(quotes, mode="fast", curve=curve)
    fast_nocurve = price_batch(quotes, mode="fast")

    # Single-quote latency on the reference (Decimal) path.
    sample = quotes[:ref_sample]
    lat_us = []
    ref_rows = []
    for q in sample:
        t = time.perf_counter_ns()
        a = (analytics_from_yield(q.bond, q.settlement, q.value) if q.quote_type == "YIELD"
             else analytics_from_clean_price(q.bond, q.settlement, q.value))
        lat_us.append((time.perf_counter_ns() - t) / 1000)
        ref_rows.append(a)

    fast_by_row = {r["row"]: r for r in fast_nocurve.rows}
    max_px_err = 0.0
    max_y_err = 0.0
    for q, a in zip(sample, ref_rows):
        f = fast_by_row.get(q.row)
        if f is None:
            continue
        max_px_err = max(max_px_err, abs(float(f["dirty_price"]) - float(a.dirty_price)))
        max_y_err = max(max_y_err, abs(float(f["yield"]) - float(a.yield_)))

    n = len(fast.rows)
    return {
        "env": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "machine": platform.machine(),
            "processor": platform.processor() or "unknown",
            "seed": seed,
        },
        "dataset": {"quotes": n_quotes, "bonds": n_bonds, "accepted": len(quotes),
                    "rejected_parse": len(rejected), "rejected_price": len(fast.rejected)},
        "parse_s": round(parse_s, 3),
        "fast_with_zspread": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in fast.timings.items()},
        "fast_no_curve_total_s": round(fast_nocurve.timings["total_s"], 4),
        "fast_throughput_quotes_per_s": round(n / fast_nocurve.timings["total_s"]),
        "solve_risk_kernel_quotes_per_s": round(n / fast_nocurve.timings["solve_risk_s"]),
        "reference_latency_us": {
            "p50": round(_pct(lat_us, 50), 1),
            "p90": round(_pct(lat_us, 90), 1),
            "p99": round(_pct(lat_us, 99), 1),
            "mean": round(statistics.fmean(lat_us), 1),
        },
        "parity_vs_reference": {"sample": len(sample), "max_abs_dirty_price_err": max_px_err,
                                "max_abs_yield_err": max_y_err},
    }

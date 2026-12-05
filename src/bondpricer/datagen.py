"""Seeded synthetic market data (term sheets, quotes, zero curve).

Deterministic for a given seed so benchmark runs are reproducible, but varied
enough (all conventions, stubs, zeros, deep discounts, negative yields) to act
as out-of-sample stress input rather than a fitted fixture.
"""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path

DAY_COUNTS = ["ACT/ACT", "ACT/ACT-ISDA", "30/360", "30E/360", "30/360ISDA", "ACT/365F", "ACT/360"]
FREQS = [1, 2, 2, 2, 4, 12, 0]
SETTLEMENT = date(2026, 12, 7)

CURVE = [(0.25, 0.0510), (0.5, 0.0505), (1, 0.0490), (2, 0.0470), (3, 0.0460), (5, 0.0455),
         (7, 0.0460), (10, 0.0470), (20, 0.0490), (30, 0.0495)]

FIELDS = ["bond_id", "issue_date", "maturity", "coupon_rate", "frequency", "day_count",
          "settlement", "quote_type", "quote", "first_coupon", "eom"]


def make_bonds(n: int, rng: random.Random) -> list[dict]:
    bonds = []
    for i in range(n):
        freq = rng.choice(FREQS)
        issue = SETTLEMENT - timedelta(days=rng.randint(1, 365 * 15))
        maturity = SETTLEMENT + timedelta(days=rng.randint(10, 365 * 30))
        if rng.random() < 0.3:  # snap to month end to exercise EOM rules
            nxt = date(maturity.year + (maturity.month == 12), maturity.month % 12 + 1, 1)
            maturity = nxt - timedelta(days=1)
        coupon = 0.0 if freq == 0 else round(rng.uniform(0.0, 0.12), 4)
        bonds.append(
            {
                "bond_id": f"SYN{i:06d}",
                "issue_date": issue.isoformat(),
                "maturity": maturity.isoformat(),
                "coupon_rate": f"{coupon:.4f}",
                "frequency": freq,
                "day_count": rng.choice(DAY_COUNTS),
                "first_coupon": "",
                "eom": rng.choice(["true", "false"]),
            }
        )
    return bonds


def make_quotes(bonds: list[dict], n: int, rng: random.Random) -> list[dict]:
    rows = []
    for _ in range(n):
        b = rng.choice(bonds)
        if rng.random() < 0.5:
            qt = "YIELD"
            q = f"{rng.choice([rng.uniform(-0.005, 0.02), rng.uniform(0.02, 0.09), rng.uniform(0.09, 0.4)]):.6f}"
        else:
            qt = "CLEAN_PRICE"
            q = f"{rng.choice([rng.uniform(20, 70), rng.uniform(70, 130), rng.uniform(130, 160)]):.4f}"
        rows.append({**b, "settlement": SETTLEMENT.isoformat(), "quote_type": qt, "quote": q})
    return rows


def write_dataset(out_dir: str | Path, n_bonds: int, n_quotes: int, seed: int) -> tuple[Path, Path]:
    rng = random.Random(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    quotes_path = out / "quotes.csv"
    curve_path = out / "curve.csv"
    rows = make_quotes(make_bonds(n_bonds, rng), n_quotes, rng)
    with open(quotes_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    with open(curve_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tenor_years", "zero_rate"])
        w.writerows(CURVE)
    return quotes_path, curve_path

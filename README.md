# yubi-challenge-bond-pricing

**Problem 1 – High-Precision Bond Pricing Engine.** A deterministic fixed-rate bond pricer with two paths:

* a **Decimal reference path** (40 significant digits, banker's rounding) that is the source of truth, and
* a **vectorised numpy path** for throughput, held to the reference by parity tests.

It turns a CSV of term sheets plus quotes (yield or clean price) into price, yield, accrued interest, Macaulay/modified duration, convexity, DV01, yield elasticity and the z-spread over a zero curve.

## Run it (one command)

```bash
make run          # docker build + run: test suite, then end-to-end demo + 100k-quote benchmark
```

The run takes well under 3 minutes: tests plus demo finish in about 20s once the image is built. Without Docker:

```bash
python -m venv .venv && . .venv/bin/activate
make local-install   # installs exactly requirements.lock (--no-deps)
make test            # 77 tests incl. Hypothesis property suites
make demo            # same as the container's default command
```

Price your own file:

```bash
python -m bondpricer price --input data/sample_quotes.csv \
    --curve data/sample_curve.csv --curve-date 2026-12-07 --out out/results.csv [--mode reference]
```

Output goes to `out/results.csv`. Rejected rows go to `out/results_rejected.csv` with a reason for each.

### Input format

| column | example | notes |
|---|---|---|
| bond_id | `SYN000001` | one term sheet per id (conflicts are rejected) |
| issue_date, maturity, settlement | `2020-05-15` | ISO dates |
| coupon_rate | `0.0625` | annual, decimal |
| frequency | `2` | 1, 2, 3, 4, 6, 12, or 0 for zero-coupon |
| day_count | `ACT/ACT` | ACT/ACT(-ICMA), ACT/ACT-ISDA, 30/360(US), 30E/360, 30/360ISDA, ACT/365F, ACT/360 |
| quote_type, quote | `YIELD,0.055` / `CLEAN_PRICE,101.25` | |
| first_coupon, eom, redemption, bdc | optional | first-coupon stub, end-of-month rule, redemption per 100, business-day convention |

## Execution flow

```
CSV ──parse/validate──► Quote[] ──► CashFlowCache (one schedule per bond+settle)
                                         │
             ┌───────────────────────────┴──────────────────────────┐
        reference mode                                         fast mode
   Decimal per quote (pricing.py)           bucket by cash-flow width (2^k columns)
   safeguarded Newton yield solve           float matrices per unique bond → gather rows
                                            vectorised Newton yield / risk / z-spread
                                            unsolved rows → Decimal fallback → else reject
             └───────────────────────────┬──────────────────────────┘
                                   results.csv + rejected.csv
```

## Layout

```
src/bondpricer/
  precision.py   decimal context, output quanta
  daycount.py    7 day-count conventions (exact Decimal year fractions)
  calendar.py    holiday calendars, business-day rolling, month arithmetic
  schedule.py    backward schedule generation, short/long first stubs, ICMA reference periods
  bond.py        term sheet, accrued interest, settlement-relative cash flows
  pricing.py     reference price<->yield, duration, convexity, DV01, elasticity
  curve.py       log-linear zero curve, curve pricing, scalar z-spread
  vectorized.py  numpy batch kernels (bucketed), vectorised z-spread
  engine.py      CSV pipeline, caching, fallback/rejection logic
  datagen.py     seeded stress-data generator     bench.py  benchmark harness
  cli.py         price | generate | bench | demo
tests/           unit, edge-case, parity and property-based invariant suites
```

See [SUBMISSION.md](SUBMISSION.md) for the design write-up and benchmarks.

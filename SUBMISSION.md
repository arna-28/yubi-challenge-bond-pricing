# Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** Arna Bhattacharya
**Institution & Roll Identifier:** VIT | 23BCE1505
**GitHub Repository Link:** https://github.com/arna-28/yubi-challenge-bond-pricing
**Target Commit Hash:** 058cd41
## 1. Problem Definition
Price fixed-rate bonds deterministically and at volume. Correctness depends on conventions as much as maths: day counts, stubs, end-of-month rolls and accrued interest. A one-day schedule error moves the price by basis points.

## 2. Solution Approach
1. Supply a CSV of term sheets and quotes (yield or clean price), plus an optional zero curve.
2. Rows are validated; malformed ones go to `rejected.csv` with a reason, never failing the batch.
3. Get price, yield, accrued, durations, convexity, DV01, yield elasticity and z-spread.

**Trade-off:** the Decimal path is exact (~1 ms/quote); the numpy path does ~165k quotes/s. I keep both and make their parity a tested invariant.

## 3. User Interface
A CLI (`price | generate | bench | demo`), CSV in and out: a pricing engine sits behind other systems, so a batch contract fits.

## 4. System Architecture & Technical Approach
**Formulation:** dirty price = Σ CFₖ·(1+y/f)^(−tₖ), with tₖ measured in coupon periods. The first exponent is w = (1 − accrual ratio)·units(current period), which matches SIA's DSC = E − A for 30/360. Regular coupons pay exactly c/f. Day counts drive stub coupons, accrued interest and exponents only.

- **Schedules** are generated backwards, and every date is computed from the maturity anchor so no drift can build up. ACT/ACT ICMA long stubs are summed over notional reference periods.
- **Yield solver:** Newton guarded by a bisection bracket; price is strictly decreasing and convex in yield, so convergence is guaranteed.
- **Fast path:** cash flows sit in zero-padded matrices that are **bucketed by power-of-two width**. Matrices are built once per unique (bond, settlement) and then gathered per quote. Newton runs over the whole batch and stops updating rows that have converged.
- **Curve:** linear in r·t (piecewise-flat forwards); z-spread by Newton on settlement-forwarded weights.
- **Elasticity:** the problem's "price elasticity" is implemented as yield elasticity, (dP/P)/(dy/y) = −modified duration × yield.
## 5. Invariants & Edge Conditions
Tested with Hypothesis, 300 random term sheets per property:
- yield → price → yield round-trips within 1e-20
- price is strictly decreasing and convex in yield
- 0 ≤ accrued ≤ period coupon, and accrued is 0 on a coupon date
- undiscounted cash flows equal remaining coupons plus redemption
- clean price stays continuous across coupon dates
- output is deterministic and independent of the caller's decimal context
- fast path matches reference within 1e-9 on price and 1e-10 on yield

External anchors: Excel's documented PRICE/YIELD examples and the ISDA ACT/ACT memo.

Edge cases: short/long stubs, zero-coupon bonds, EOM and February rules, weekend rolls, negative yields, prices from 1 to 400, the final period, and absurd quotes (a 16-day bond at 47.6). One case is **30E/360 when the settlement falls on the 30th and the final coupon on the 31st**: zero convention-days remain, so yield is undefined and the engine rejects the quote explicitly.

## 6. Benchmarks
2-vCPU Intel Xeon 2.30GHz, Python 3.13, numpy 2.2.3, single-threaded. 100k seeded quotes (seed 7) on 5k bonds, all 7 day counts, frequencies 0–12, half price and half yield quotes.

| metric | result |
|---|---|
| Full fast pipeline incl. z-spread | 3.1 s (was 79.5 s before bucketing/Newton z-spread) |
| Solve + risk kernel | ~165k quotes/s |
| Reference path latency p50 / p99 | ~0.73 ms / ~8.9 ms |
| Max parity error (500 sampled) | price 5e-11, yield 5e-13 |

Reproduce with `python -m bondpricer bench`.

## 7. Trade-Offs & Scalability
- Decimal exactness costs ~50× speed, so it serves audit and reference, not bulk work.
- Curve maths is float64: Decimal exp/log adds cost but no accuracy that matters at a 1e-10 price.
- Not modelled: ex-coupon periods, back stubs, final-period simple interest, callables, floaters.

**At 10× load** (1M quotes) the bottlenecks are Python-side (CSV parsing, schedule building, formatting), not the vectorised kernels. Remediation: shard by bond_id across processes, a persistent schedule cache keyed on term sheet, and columnar I/O (Arrow/Parquet).

## 8. AI Assistance Audit Log
**Tools used:** Claude (Anthropic) as a pair programmer.

Flaws it introduced, and how they were diagnosed:
1. **Padded matrices:** the first fast path padded every row to the widest bond (360 columns), so the benchmark took 79.5 s. Profiling showed padding and z-spread bisection dominant; fixed with width bucketing and Newton.
2. **Test precision:** expectations were computed in Python's default 28-digit context (even `-x` re-rounds), so they "failed" against 40-digit output. Fixed with an autouse fixture and `copy_negate()`.
3. **Missed edge case:** the 30E/360 zero-time case was not anticipated. Hypothesis found it.
4. **Misleading error:** the `Bond` class validated maturity lazily, so a maturity before the issue date was reported as a settlement error.


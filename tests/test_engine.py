import csv
from datetime import date

import pytest

from bondpricer.engine import parse_quotes, price_batch

HEADER = "bond_id,issue_date,maturity,coupon_rate,frequency,day_count,settlement,quote_type,quote\n"
GOOD = [
    "A,2020-05-15,2030-05-15,0.0625,2,ACT/ACT,2026-12-07,YIELD,0.055",
    "A,2020-05-15,2030-05-15,0.0625,2,ACT/ACT,2026-12-07,CLEAN_PRICE,102.3167685814",
    "B,2024-03-01,2034-03-01,0.04,4,30E/360,2026-12-07,CLEAN_PRICE,97.25",
    "Z,2024-01-15,2029-01-15,0,0,ACT/365F,2026-12-07,YIELD,0.04",
]
BAD = [
    "C,2020-01-01,2019-01-01,0.05,2,ACT/ACT,2026-12-07,YIELD,0.05",  # maturity < issue
    "D,2020-01-01,2030-01-01,0.05,2,BUS/252,2026-12-07,YIELD,0.05",  # unknown day count
    "E,2020-01-01,2030-01-01,0.05,2,ACT/ACT,2031-01-01,YIELD,0.05",  # settle after maturity
    "F,2020-01-01,2030-01-01,0.05,2,ACT/ACT,2026-12-07,SPREAD,0.05",  # bad quote type
    "G,2020-01-01,2030-01-01,0.05,2,ACT/ACT,2026-12-07,YIELD,NaN",  # non-finite
    "A,2020-05-15,2031-05-15,0.0625,2,ACT/ACT,2026-12-07,YIELD,0.05",  # conflicting term sheet
]


@pytest.fixture
def quotes_file(tmp_path):
    p = tmp_path / "q.csv"
    p.write_text(HEADER + "\n".join(GOOD + BAD) + "\n")
    return p


def test_bad_rows_rejected_with_reason(quotes_file):
    quotes, rejected = parse_quotes(quotes_file)
    assert len(quotes) == len(GOOD)
    assert len(rejected) == len(BAD)
    assert all(r["error"] for r in rejected)
    assert {r["bond_id"] for r in rejected} == {"C", "D", "E", "F", "G", "A"}


def test_fast_and_reference_agree(quotes_file):
    quotes, _ = parse_quotes(quotes_file)
    fast = price_batch(quotes, mode="fast").rows
    ref = price_batch(quotes, mode="reference").rows
    for f, r in zip(fast, ref):
        assert f["bond_id"] == r["bond_id"]
        for k in ("clean_price", "dirty_price", "accrued", "modified_duration"):
            assert abs(float(f[k]) - float(r[k])) < 1e-8, k
        assert abs(float(f["yield"]) - float(r["yield"])) < 1e-10


def test_yield_and_price_quotes_of_same_bond_are_consistent(quotes_file):
    quotes, _ = parse_quotes(quotes_file)
    rows = price_batch(quotes, mode="fast").rows
    assert abs(float(rows[1]["yield"]) - 0.055) < 1e-11


def test_cache_reuses_cash_flows(quotes_file):
    quotes, _ = parse_quotes(quotes_file)
    res = price_batch(quotes, mode="fast")
    assert res.timings["cache_hits"] == 1  # bond A twice on the same date


def test_unknown_mode(quotes_file):
    quotes, _ = parse_quotes(quotes_file)
    with pytest.raises(ValueError):
        price_batch(quotes, mode="turbo")


def test_empty_file(tmp_path):
    p = tmp_path / "e.csv"
    p.write_text(HEADER)
    quotes, rejected = parse_quotes(p)
    assert quotes == [] and rejected == []


def test_absurd_price_is_rejected_not_fatal(tmp_path):
    """A bond 16 days from maturity quoted at 47.6 implies a ~10^6 % yield."""
    p = tmp_path / "a.csv"
    p.write_text(HEADER + GOOD[0] + "\n" +
                 "X,2015-02-10,2026-12-23,0.0737,1,ACT/360,2026-12-07,CLEAN_PRICE,47.585\n")
    quotes, rejected = parse_quotes(p)
    res = price_batch(quotes, mode="fast")
    assert len(res.rows) == 1 and res.rows[0]["bond_id"] == "A"
    assert len(res.rejected) == 1 and "yield solve failed" in res.rejected[0]["error"]


def test_engine_parity_on_generated_stress_data(tmp_path):
    """Mixed conventions/widths: bucketed fast path == Decimal reference row by row."""
    from bondpricer.datagen import write_dataset

    qpath, _ = write_dataset(tmp_path, n_bonds=150, n_quotes=600, seed=123)
    quotes, _ = parse_quotes(qpath)
    fast = {r["row"]: r for r in price_batch(quotes, mode="fast").rows}
    ref = {r["row"]: r for r in price_batch(quotes, mode="reference").rows}
    assert set(fast) == set(ref)
    for row, r in ref.items():
        f = fast[row]
        scale = max(1.0, float(r["dirty_price"]) / 100)
        assert abs(float(f["dirty_price"]) - float(r["dirty_price"])) < 1e-8 * scale
        assert abs(float(f["yield"]) - float(r["yield"])) < 1e-10

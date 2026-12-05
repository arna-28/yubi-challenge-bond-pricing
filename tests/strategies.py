"""Hypothesis strategies generating random but valid term sheets."""

from datetime import date, timedelta
from decimal import Decimal

from hypothesis import strategies as st

from bondpricer.bond import Bond
from bondpricer.daycount import DayCount

CONVENTIONS = list(DayCount)


@st.composite
def bonds_and_settlements(draw):
    issue = draw(st.dates(min_value=date(2000, 1, 1), max_value=date(2030, 12, 31)))
    tenor_days = draw(st.integers(min_value=40, max_value=365 * 40))
    maturity = issue + timedelta(days=tenor_days)
    freq = draw(st.sampled_from([0, 1, 2, 4, 12]))
    coupon = Decimal(0) if freq == 0 else Decimal(draw(st.integers(min_value=0, max_value=2000))) / 10_000
    bond = Bond(
        bond_id="H",
        issue_date=issue,
        maturity=maturity,
        coupon_rate=coupon,
        frequency=freq,
        day_count=draw(st.sampled_from(CONVENTIONS)),
        end_of_month=draw(st.booleans()),
        long_first_stub=draw(st.booleans()),
    )
    settle_off = draw(st.integers(min_value=0, max_value=tenor_days - 1))
    settle = issue + timedelta(days=settle_off)
    return bond, settle


yields = st.integers(min_value=-200, max_value=3000).map(lambda bp: Decimal(bp) / 10_000)

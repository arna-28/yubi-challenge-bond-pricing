from datetime import date

import pytest

from bondpricer.calendar import BusinessDayConvention, HolidayCalendar, add_months, is_month_end
from bondpricer.schedule import generate_schedule


def test_regular_semiannual_count_and_contiguity():
    p = generate_schedule(date(2020, 5, 15), date(2030, 5, 15), 2)
    assert len(p) == 20
    assert p[0].accrual_start == date(2020, 5, 15)
    assert p[-1].accrual_end == date(2030, 5, 15)
    for a, b in zip(p, p[1:]):
        assert a.accrual_end == b.accrual_start  # no gaps, no overlaps
    assert not any(x.is_stub for x in p)


def test_end_of_month_rule_keeps_month_ends():
    p = generate_schedule(date(2024, 8, 31), date(2029, 8, 31), 4)
    assert all(is_month_end(x.accrual_end) for x in p)
    assert date(2025, 2, 28) in [x.accrual_end for x in p]


def test_no_eom_does_not_drift():
    # Without EOM, dates are clamped from the maturity anchor, not iterated.
    p = generate_schedule(date(2024, 1, 31), date(2026, 1, 31), 4, end_of_month=False)
    ends = [x.accrual_end for x in p]
    assert date(2025, 10, 31) in ends  # would be 30th if we iterated from Apr 30
    assert date(2025, 4, 30) in ends


def test_short_first_stub():
    p = generate_schedule(date(2021, 1, 10), date(2026, 6, 15), 2)
    assert p[0].is_stub and p[0].accrual_end == date(2021, 6, 15)
    assert p[0].references == ((date(2020, 12, 15), date(2021, 6, 15)),)


def test_long_first_stub():
    p = generate_schedule(date(2021, 1, 10), date(2026, 6, 15), 2, long_first_stub=True)
    assert p[0].is_stub and p[0].accrual_end == date(2021, 12, 15)
    assert p[0].regular_units == 2


def test_explicit_first_coupon_must_be_on_cycle():
    with pytest.raises(ValueError):
        generate_schedule(date(2021, 1, 10), date(2026, 6, 15), 2, first_coupon=date(2021, 7, 1))
    p = generate_schedule(date(2021, 1, 10), date(2026, 6, 15), 2, first_coupon=date(2021, 12, 15))
    assert p[0].accrual_end == date(2021, 12, 15) and p[0].is_stub


def test_payment_dates_roll_but_accrual_dates_do_not():
    # 15 Mar 2025 is a Saturday.
    p = generate_schedule(date(2024, 9, 15), date(2026, 3, 15), 2)
    per = next(x for x in p if x.accrual_end == date(2025, 3, 15))
    assert per.payment_date == date(2025, 3, 17)


def test_modified_following_stays_in_month():
    cal = HolidayCalendar()
    # 31 May 2025 is a Saturday -> following is 2 June, modified following is 30 May
    assert cal.adjust(date(2025, 5, 31), BusinessDayConvention.FOLLOWING) == date(2025, 6, 2)
    assert cal.adjust(date(2025, 5, 31), BusinessDayConvention.MODIFIED_FOLLOWING) == date(2025, 5, 30)


def test_holiday_calendar_and_business_day_arithmetic():
    cal = HolidayCalendar("X", frozenset({date(2025, 12, 25)}))
    assert cal.add_business_days(date(2025, 12, 24), 1) == date(2025, 12, 26)
    assert cal.add_business_days(date(2025, 12, 26), 1) == date(2025, 12, 29)


def test_zero_coupon_single_period():
    p = generate_schedule(date(2024, 1, 1), date(2029, 1, 1), 0)
    assert len(p) == 1


@pytest.mark.parametrize("bad", [5, 7, -2])
def test_bad_frequency(bad):
    with pytest.raises(ValueError):
        generate_schedule(date(2024, 1, 1), date(2029, 1, 1), bad)


def test_maturity_before_issue():
    with pytest.raises(ValueError):
        generate_schedule(date(2024, 1, 1), date(2023, 1, 1), 2)


def test_add_months_clamps():
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2024, 2, 29), -12) == date(2023, 2, 28)
    assert add_months(date(2024, 4, 30), 1, end_of_month=True) == date(2024, 5, 31)

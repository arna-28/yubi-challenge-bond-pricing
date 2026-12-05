from datetime import date
from decimal import Decimal, localcontext

import pytest

from bondpricer.bond import Bond
from bondpricer.daycount import DayCount
from bondpricer.precision import CONTEXT


@pytest.fixture(autouse=True)
def engine_precision():
    """Compute test-side expectations at the engine's 40-digit precision.

    Without this, expressions like ``clean + accrued`` in a test are rounded
    to Python's default 28 digits and spuriously differ from engine output.
    """
    with localcontext(CONTEXT):
        yield


@pytest.fixture
def ust_like() -> Bond:
    """10y semiannual ACT/ACT ICMA bond (US Treasury style)."""
    return Bond("UST30", date(2020, 5, 15), date(2030, 5, 15), Decimal("0.0625"), 2, DayCount.ACT_ACT_ICMA)


@pytest.fixture
def corp_30360() -> Bond:
    return Bond("CORP", date(2007, 11, 15), date(2017, 11, 15), Decimal("0.0575"), 2, DayCount.THIRTY_360_US)

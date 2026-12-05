"""Numerical parity: numpy fast path vs Decimal reference path."""

from decimal import Decimal

import numpy as np
from hypothesis import given, settings, strategies as st

from bondpricer import vectorized as vec
from bondpricer.pricing import analytics_from_yield

from .strategies import bonds_and_settlements, yields

PRICE_TOL = 1e-9  # per 100 face
YIELD_TOL = 1e-10


@settings(max_examples=60, deadline=None)
@given(st.lists(st.tuples(bonds_and_settlements(), yields), min_size=1, max_size=25))
def test_fast_path_matches_reference(batch):
    batch = [x for x in batch if any(t > 0 for t in x[0][0].cash_flows(x[0][1]).periods)]
    if not batch:
        return
    refs = [analytics_from_yield(b, s, y) for (b, s), y in batch]
    flows = [b.cash_flows(s) for (b, s), _ in batch]
    cfm = vec.CashFlowMatrix.from_cashflows(flows)
    ys = np.array([float(y) for _, y in batch])

    dirty, mac, mod, conv = vec.risk(cfm, ys)
    for i, r in enumerate(refs):
        scale = max(1.0, float(r.dirty_price) / 100)
        assert abs(dirty[i] - float(r.dirty_price)) < PRICE_TOL * scale
        assert abs(mod[i] - float(r.modified_duration)) < 1e-9 * max(1.0, float(r.modified_duration))
        assert abs(conv[i] - float(r.convexity)) < 1e-7 * max(1.0, float(r.convexity))

    solved = vec.yield_from_dirty(cfm, np.array([float(r.dirty_price) for r in refs]))
    for i, r in enumerate(refs):
        assert abs(solved[i] - float(r.yield_)) < YIELD_TOL


def test_padding_does_not_leak_between_rows(ust_like):
    from datetime import date

    long_cf = ust_like.cash_flows(date(2021, 1, 4))
    short_cf = ust_like.cash_flows(date(2030, 1, 4))
    together = vec.CashFlowMatrix.from_cashflows([long_cf, short_cf])
    alone = vec.CashFlowMatrix.from_cashflows([short_cf])
    y = np.array([0.04, 0.04])
    assert vec.dirty_price(together, y)[1] == vec.dirty_price(alone, y[:1])[0]
    assert Decimal(0) not in short_cf.amounts

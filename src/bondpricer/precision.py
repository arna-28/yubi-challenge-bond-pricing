"""Single source of truth for decimal precision and rounding.

All reference-path arithmetic runs inside a 40-significant-digit context with
banker's rounding. Using one dedicated context (instead of mutating the
thread-global one) keeps results identical regardless of what the caller has
done to ``decimal.getcontext()``.
"""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext

PRECISION = 40
CONTEXT = Context(prec=PRECISION, rounding=ROUND_HALF_EVEN)

# Output quantum: prices are reported to 1e-10 per 100 face, yields to 1e-12.
PRICE_QUANTUM = Decimal("1e-10")
YIELD_QUANTUM = Decimal("1e-12")


def D(x) -> Decimal:  # noqa: N802 - short constructor used everywhere
    """Exact Decimal constructor. Floats go through ``repr`` to avoid binary noise."""
    if isinstance(x, Decimal):
        return x
    if isinstance(x, float):
        return Decimal(repr(x))
    return Decimal(x)


def ctx():
    """Context manager activating the engine's decimal context."""
    return localcontext(CONTEXT)

"""
growth.py — percentage growth between two numbers, in exact decimal arithmetic.

The one place growth is calculated. The in-app agent (agent_tools.py) checks
its evidence first and then calls this. It imports only the standard library,
so another program can reuse the maths without loading documents or search.
"""

from decimal import ROUND_HALF_UP, Decimal, localcontext


def growth_between(current: Decimal, previous: Decimal) -> dict:
    """
    Change and percentage growth from previous to current. Both must be finite
    and on the same scale. Growth from a zero or negative base is undefined:
    growth_percent is None and "note" says why.
    """
    with localcontext() as dec:
        dec.prec = 50  # the default 28 digits can't hold the largest allowed ratio to 2 decimals
        change = current - previous
        growth = (change / previous * 100).quantize(Decimal("0.01"), ROUND_HALF_UP) if previous > 0 else None

    result = {"change": f"{change.normalize():f}", "growth_percent": f"{growth:f}" if growth is not None else None}
    if previous == 0:
        result.update(direction="undefined", note="The previous value is zero, so a percentage change is undefined.")
    elif previous < 0:
        result.update(direction="undefined", note="The previous value is negative, so a percentage change isn't meaningful.")
    else:
        result["direction"] = "growth" if change > 0 else "decline" if change < 0 else "no change"
    return result

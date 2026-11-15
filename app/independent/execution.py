"""Pure execution contract for the independent live-paper learning path.

Mirrors ``foreign-b/backend/src/modules/independent/execution.ts``. The backend
computes and STORES the execution-adjusted verdict on each PaperTrade; this
module supplies the shared contract, the verdict->label mapping used by the
observation-fed dataset builder, and a pure cost settlement for parity tests.
Nothing here does I/O or recomputes a verdict from candles.
"""

from __future__ import annotations

EXECUTION_ASSUMPTIONS_VERSION = "paper-exec-1.0.0"

#: Gross-R decisive statuses (Fork A: classification unchanged).
DECISIVE_STATUSES: tuple[str, ...] = ("TARGET_REACHED", "STOP_REACHED")


def is_decisive(status: str) -> bool:
    return status in DECISIVE_STATUSES


def verdict_to_label(status: str, cost_adjusted_r: float | None) -> int | None:
    """Map a stored execution-adjusted verdict to a binary training label.

    The decisive set is gross-R based (unchanged). The label value is the sign
    of the execution-adjusted R: a target whose costs ate the profit is a loss.
    Non-decisive statuses and a missing cost-adjusted R carry no label.
    """
    if not is_decisive(status) or cost_adjusted_r is None:
        return None
    return 1 if cost_adjusted_r > 0 else 0


def cost_adjusted_r(
    *, gross_move: float, gross_risk: float, fill: float, exit_fill: float,
    direction: str, units: float, risk_amount: float, spread_pips: float,
    slippage_pips: float, commission_per_lot: float, swap_per_day: float,
    pip_size: float, lot_size: float, holding_days: float,
) -> float | None:
    """Pure mirror of the backend ``settled`` cost-adjusted R (parity only).

    ``gross_move``/``gross_risk`` document the mid-to-mid trade; ``fill`` and
    ``exit_fill`` are the bid/ask execution prices the backend actually
    settled at, so spread/slippage are already inside them. Costs are the true
    monetary drag (commission both sides + swap over the holding period).
    """
    if risk_amount <= 0:
        return None
    sign = 1.0 if direction == "BUY" else -1.0
    price_pnl = (exit_fill - fill) * sign * units
    lots = units / lot_size if lot_size > 0 else 0.0
    commission = commission_per_lot * lots * 2.0
    swap = swap_per_day * lots * holding_days
    actual_monetary_pnl = price_pnl - commission - swap
    return round(actual_monetary_pnl / risk_amount, 4)
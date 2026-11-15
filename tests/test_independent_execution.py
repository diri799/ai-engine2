import math

import pytest

from app.independent.execution import (
    DECISIVE_STATUSES,
    EXECUTION_ASSUMPTIONS_VERSION,
    cost_adjusted_r,
    is_decisive,
    verdict_to_label,
)


def test_version_matches_backend_contract():
    assert EXECUTION_ASSUMPTIONS_VERSION == "paper-exec-1.0.0"


def test_decisive_statuses_are_gross_r_target_and_stop():
    assert DECISIVE_STATUSES == ("TARGET_REACHED", "STOP_REACHED")


@pytest.mark.parametrize("status", ["TARGET_REACHED", "STOP_REACHED"])
def test_decisive_statuses_are_decisive(status):
    assert is_decisive(status) is True


@pytest.mark.parametrize(
    "status", ["AMBIGUOUS", "EXPIRED", "ENTRY_NOT_REACHED", "INVALIDATED"]
)
def test_non_decisive_statuses_are_not_decisive(status):
    assert is_decisive(status) is False


def test_target_with_positive_cost_adjusted_r_is_a_win():
    assert verdict_to_label("TARGET_REACHED", 1.8) == 1


def test_target_whose_costs_ate_the_profit_is_a_loss():
    # Fork A: gross win, but execution-adjusted R <= 0 labels 0.
    assert verdict_to_label("TARGET_REACHED", -0.1) == 0


def test_stop_is_always_a_loss():
    assert verdict_to_label("STOP_REACHED", -1.0) == 0


@pytest.mark.parametrize(
    "status", ["AMBIGUOUS", "EXPIRED", "ENTRY_NOT_REACHED", "INVALIDATED"]
)
def test_non_decisive_has_no_label(status):
    assert verdict_to_label(status, 1.0) is None


def test_decisive_without_cost_adjusted_r_has_no_label():
    assert verdict_to_label("TARGET_REACHED", None) is None


def test_cost_adjusted_r_matches_backend_settlement():
    # BUY, mid entry 1.1000, stop 1.0900 (gross risk 0.0100), target 1.1200.
    # Spread 2 pips, slippage 0.5 pips, commission 7/lot, swap 0, lot 100000.
    # units sized so stop loses risk_amount=100: units = 100 / 0.0100 = 10000.
    value = cost_adjusted_r(
        gross_move=0.0200, gross_risk=0.0100,
        fill=1.10015, exit_fill=1.11985, direction="BUY",
        units=10000.0, risk_amount=100.0,
        spread_pips=2.0, slippage_pips=0.5, commission_per_lot=7.0,
        swap_per_day=0.0, pip_size=0.0001, lot_size=100000.0, holding_days=0.0,
    )
    assert value is not None
    # actual money = (1.11985 - 1.10015) * 10000 = 197; commission = 7 * 0.1 * 2 = 1.4
    # cost-adjusted money = 195.6; R = 195.6 / 100 = 1.956
    assert math.isclose(value, 1.956, abs_tol=1e-4)


def test_cost_adjusted_r_none_when_no_capital():
    assert cost_adjusted_r(
        gross_move=0.02, gross_risk=0.01, fill=1.1, exit_fill=1.12,
        direction="BUY", units=10000.0, risk_amount=0.0,
        spread_pips=2.0, slippage_pips=0.5, commission_per_lot=7.0,
        swap_per_day=0.0, pip_size=0.0001, lot_size=100000.0, holding_days=0.0,
    ) is None
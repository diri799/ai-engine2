"""Configurable strategy knobs preserve their historical defaults.

These tests prove that target R-multiples and the retracement entry distance
can be configured without changing the default behaviour, and that the
independent generator reads its target multiples from the environment.
"""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from app.config import get_settings
from app.data.schemas import AnalysisRequest, Direction, SetupType, StrategyConfig, Timeframe
from app.features.indicators import add_indicators
from app.features.market_structure import analyse
from app.strategies.candidates import generate
from app.strategies.pipeline import run_analysis
from tests.helpers import drifting_closes, price_frame, request_from_closes, trending_closes

ALL_SETUPS = [
    SetupType.BOS_CONTINUATION,
    SetupType.CHOCH_REVERSAL,
    SetupType.LIQUIDITY_SWEEP_REVERSAL,
    SetupType.ORDER_BLOCK_REACTION,
    SetupType.FVG_RETRACEMENT,
]


def _config(**overrides) -> StrategyConfig:
    base = {
        "version": "smc-hybrid-1.0.0",
        "minRewardRisk": 1.5,
        "minSetupScore": 40,
        "expiryMinutes": 240,
        "maxSpreadPips": 2,
        "setupTypes": ALL_SETUPS,
    }
    base.update(overrides)
    return StrategyConfig(**base)


def _signal_frame():
    closes = [1.1000 + 0.004 * math.sin(2 * math.pi * index / 16) for index in range(220)]
    closes.extend(1.1005 + 0.00075 * index for index in range(12))
    closes.extend(1.1090 - 0.0004 * index for index in range(4))
    frame = add_indicators(price_frame(closes))
    frame["session"] = ["london"] * len(frame)
    structure = analyse(frame, None, "EUR/USD", Timeframe.H1)
    return frame, structure


def _retracement_frame():
    # A downtrend whose order block sits ~0.1 ATR from the last close: admitted
    # at the historical 2.5 ATR distance, gated out by a near-zero distance.
    frame = add_indicators(price_frame(drifting_closes(-0.0004)))
    frame["session"] = ["london"] * len(frame)
    structure = analyse(frame, None, "EUR/USD", Timeframe.H1)
    return frame, structure


def test_strategy_config_defaults_preserve_historical_levels():
    config = _config()
    assert config.targetRMultiples == [2.0, 3.2]
    assert config.entryMaxDistanceAtr == 2.5


def test_strategy_config_rejects_invalid_target_multiples():
    with pytest.raises(ValidationError):
        _config(targetRMultiples=[2.0])
    with pytest.raises(ValidationError):
        _config(targetRMultiples=[3.0, 2.0])
    with pytest.raises(ValidationError):
        _config(targetRMultiples=[0.0, 2.0])
    with pytest.raises(ValidationError):
        _config(entryMaxDistanceAtr=0)


def test_technique_targets_follow_configured_r_multiples():
    frame, structure = _signal_frame()
    default = generate(frame, structure, _config(), "EUR/USD", Timeframe.H1)
    custom = generate(frame, structure, _config(targetRMultiples=[1.5, 2.6]), "EUR/USD", Timeframe.H1)

    assert default, "fixture must produce at least one candidate"
    assert len(default) == len(custom)
    by_id = {candidate.id(): candidate for candidate in custom}
    for candidate in default:
        other = by_id[candidate.id()]
        sign = 1.0 if candidate.direction == Direction.BUY else -1.0
        risk = candidate.risk
        assert candidate.targets[0] == pytest.approx(candidate.entry_ref + sign * 2.0 * risk)
        assert candidate.targets[1] == pytest.approx(candidate.entry_ref + sign * 3.2 * risk)
        assert other.targets[0] == pytest.approx(other.entry_ref + sign * 1.5 * risk)
        assert other.targets[1] == pytest.approx(other.entry_ref + sign * 2.6 * risk)
        assert other.reward_risk == pytest.approx(1.5)


def test_technique_retracement_entry_distance_is_configurable():
    frame, structure = _retracement_frame()
    wide = generate(frame, structure, _config(entryMaxDistanceAtr=2.5), "EUR/USD", Timeframe.H1)
    narrow = generate(frame, structure, _config(entryMaxDistanceAtr=0.001), "EUR/USD", Timeframe.H1)

    wide_ids = {candidate.id() for candidate in wide}
    narrow_ids = {candidate.id() for candidate in narrow}
    # Narrowing the distance can only remove candidates, never invent new ones.
    assert narrow_ids <= wide_ids

    retracement = {
        SetupType.CHOCH_REVERSAL,
        SetupType.ORDER_BLOCK_REACTION,
        SetupType.FVG_RETRACEMENT,
    }
    wide_retracement = {c.id() for c in wide if c.setup_type in retracement}
    narrow_retracement = {c.id() for c in narrow if c.setup_type in retracement}
    # The knob must actually gate retracement zones: a near-zero distance admits
    # strictly fewer retracement setups than the historical 2.5 ATR default.
    assert wide_retracement, "fixture must produce a retracement candidate at the default distance"
    assert narrow_retracement < wide_retracement


def test_independent_targets_default_to_historical_multiples(monkeypatch):
    monkeypatch.delenv("INDEPENDENT_TARGET_R_MULTIPLES", raising=False)
    get_settings.cache_clear()
    try:
        response = run_analysis(AnalysisRequest(**request_from_closes(trending_closes())))
        independent = response.independent
        assert independent is not None and independent.levels is not None
        assert independent.levels.rewardRisk == "2.00"
        assert get_settings().independent_target_r_multiples == (2.0, 3.0)
    finally:
        get_settings.cache_clear()


def test_independent_targets_follow_environment(monkeypatch):
    monkeypatch.setenv("INDEPENDENT_TARGET_R_MULTIPLES", "1.5,2.5")
    get_settings.cache_clear()
    try:
        response = run_analysis(AnalysisRequest(**request_from_closes(trending_closes())))
        independent = response.independent
        assert independent is not None and independent.levels is not None
        assert independent.levels.rewardRisk == "1.50"

        entry = float(independent.levels.entryPrice)
        stop = float(independent.levels.stopLoss)
        first = float(independent.levels.takeProfits[0])
        second = float(independent.levels.takeProfits[1])
        risk = abs(entry - stop)
        sign = 1.0 if independent.direction == "BUY" else -1.0
        assert first == pytest.approx(entry + sign * 1.5 * risk, abs=1e-4)
        assert second == pytest.approx(entry + sign * 2.5 * risk, abs=1e-4)
    finally:
        get_settings.cache_clear()
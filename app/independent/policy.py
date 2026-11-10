"""Conservative decision policy derived from measured outcomes.

The policy is the only learning output that can change the live generator, and
it is deliberately one-directional: it may withhold a pair or regime with
measured negative expectancy, or raise the bias and confidence floors. It can
never lower a floor, create a trade, widen a stop or invent a level.

Defaults apply whenever the stored file is missing or malformed, so a corrupt
or partial artifact can only return behaviour to the coded baseline. The
learning report keeps the evidence behind every stored value.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.independent.store import atomic_write, read_json

#: Hard floor for any learned bias threshold.
MIN_BIAS_FLOOR = 0.25
#: Hard floor for any learned confidence threshold.
MIN_CONFIDENCE_FLOOR = 0.20
#: Learned floors are capped so the model cannot be starved into silence.
MAX_BIAS_FLOOR = 0.60
MAX_CONFIDENCE_FLOOR = 0.50
#: How many prior configurations are retained for audit and rollback.
MAX_POLICY_HISTORY = 50


@dataclass(frozen=True)
class IndependentPolicy:
    version: str = "policy-default"
    pair_blocks: tuple[str, ...] = ()
    regime_blocks: tuple[str, ...] = ()
    min_bias: float = MIN_BIAS_FLOOR
    min_confidence: float = MIN_CONFIDENCE_FLOOR
    derived_from: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "pairBlocks": list(self.pair_blocks),
            "regimeBlocks": list(self.regime_blocks),
            "minBias": round(self.min_bias, 4),
            "minConfidence": round(self.min_confidence, 4),
            "derivedFrom": self.derived_from,
        }

    def with_changes(
        self,
        *,
        version: str,
        pair_blocks: tuple[str, ...],
        regime_blocks: tuple[str, ...],
        min_bias: float,
        min_confidence: float,
        derived_from: int,
    ) -> "IndependentPolicy":
        return IndependentPolicy(
            version=version,
            pair_blocks=_clean_keys(pair_blocks),
            regime_blocks=_clean_keys(regime_blocks),
            min_bias=_clamp(min_bias, MIN_BIAS_FLOOR, MAX_BIAS_FLOOR),
            min_confidence=_clamp(
                min_confidence, MIN_CONFIDENCE_FLOOR, MAX_CONFIDENCE_FLOOR
            ),
            derived_from=max(0, int(derived_from)),
        )


DEFAULT_POLICY = IndependentPolicy()


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _clean_keys(values: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    cleaned: list[str] = []
    for value in values:
        if not isinstance(value, str):
            continue
        text = value.strip()
        if text and text not in cleaned:
            cleaned.append(text)
    return tuple(cleaned)


def policy_store_dir(directory: Path | None = None) -> Path:
    path = directory or (get_settings().artifact_dir / "independent")
    path.mkdir(parents=True, exist_ok=True)
    return path


def policy_path(directory: Path | None = None) -> Path:
    return policy_store_dir(directory) / "policy.json"


def load_policy(directory: Path | None = None) -> IndependentPolicy:
    """Read the stored policy, falling back to the coded defaults on any fault."""
    path = policy_path(directory)
    if not path.is_file():
        return DEFAULT_POLICY
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return DEFAULT_POLICY
    if not isinstance(data, dict):
        return DEFAULT_POLICY
    try:
        policy = IndependentPolicy(
            version=str(data.get("version") or DEFAULT_POLICY.version),
            pair_blocks=_clean_keys(list(data.get("pairBlocks") or [])),
            regime_blocks=_clean_keys(list(data.get("regimeBlocks") or [])),
            min_bias=float(data.get("minBias", MIN_BIAS_FLOOR)),
            min_confidence=float(data.get("minConfidence", MIN_CONFIDENCE_FLOOR)),
            derived_from=int(data.get("derivedFrom", 0)),
        )
    except (TypeError, ValueError):
        return DEFAULT_POLICY
    # A stored value can never sit below the coded baseline.
    if policy.min_bias < MIN_BIAS_FLOOR or policy.min_confidence < MIN_CONFIDENCE_FLOOR:
        return DEFAULT_POLICY
    return policy


def save_policy(policy: IndependentPolicy, directory: Path | None = None) -> Path:
    path = policy_path(directory)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(policy.as_dict(), indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(temporary, path)
    return path


def policy_history_path(directory: Path | None = None) -> Path:
    return policy_store_dir(directory) / "policy_history.json"


def load_policy_history(
    limit: int = MAX_POLICY_HISTORY, directory: Path | None = None
) -> list[dict[str, Any]]:
    """Every configuration the engine has activated, newest first."""
    raw = read_json(policy_history_path(directory), [])
    if not isinstance(raw, list):
        return []
    entries = [item for item in raw if isinstance(item, dict)]
    return list(reversed(entries))[: max(0, limit)]


def append_policy_history(
    policy: IndependentPolicy,
    *,
    changed_at: str,
    adaptation_fingerprint: str | None,
    previous_version: str,
    reason: str,
    directory: Path | None = None,
) -> None:
    """Retain the activated configuration so a prior one can be restored."""
    raw = read_json(policy_history_path(directory), [])
    history = raw if isinstance(raw, list) else []
    history.append(
        {
            "version": policy.version,
            "previousVersion": previous_version,
            "policy": policy.as_dict(),
            "changedAt": changed_at,
            "adaptationFingerprint": adaptation_fingerprint,
            "reason": reason,
        }
    )
    atomic_write(policy_history_path(directory), history[-MAX_POLICY_HISTORY:])

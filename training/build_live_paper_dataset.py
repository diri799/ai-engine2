"""Build a supervised dataset from STORED live-paper observations (Fork B).

Unlike ``build_independent_dataset`` (which replays every historical bar and is
HISTORICAL_BACKTEST research-only), this builder consumes the live 34-feature
vector the backend already persisted on each AiPrediction, joined to the
resolved decisive PaperTrade execution-adjusted verdict. It never replays or
recomputes features. The label is the stored execution-adjusted verdict sign
(Fork A); the decisive set is gross-R based and unchanged.

Outputs artifacts/datasets/dsi-<timestamp>.csv.gz + .meta.json tagged
LIVE_PAPER_TRADE, and registers the dataset. The ``dsi-`` family prefix is
preserved; evidenceSource is the orthogonal source axis.
"""

from __future__ import annotations

from pathlib import Path

from app.independent.execution import EXECUTION_ASSUMPTIONS_VERSION
from training import build_observation_dataset

LABEL_DEFINITION = (
    "1 = the stored live-paper trade reached its first target before its stop "
    "and its execution-adjusted realized R (after spread, slippage, commission "
    "and swap) is positive; 0 = stop first, or a target whose costs removed the "
    "profit. Decisive set is gross-R based (TARGET_REACHED/STOP_REACHED); "
    "ambiguous, expired, entry-not-reached and invalidated trades carry no label "
    "and are excluded. Features are the stored live vector, never recomputed."
)

EVIDENCE_SOURCE = "LIVE_PAPER_TRADE"


def build(
    observations_dir: Path,
    output_dir: Path,
    *,
    execution_assumptions_version: str = EXECUTION_ASSUMPTIONS_VERSION,
) -> Path:
    return build_observation_dataset.build(
        observations_dir,
        output_dir,
        evidence_source=EVIDENCE_SOURCE,
        execution_environment=None,
        execution_assumptions_version=execution_assumptions_version,
        label_definition=LABEL_DEFINITION,
        sampling_mode="stored-live-paper-observations",
        display_name="live-paper",
    )

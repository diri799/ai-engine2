from pathlib import Path

from training.build_observation_dataset import (
    BROKER_EXECUTION_ASSUMPTIONS_VERSION,
    build as build_observations,
)

EVIDENCE_SOURCE = "BROKER_DEMO_TRADE"
EXECUTION_ASSUMPTIONS_VERSION = BROKER_EXECUTION_ASSUMPTIONS_VERSION
LABEL_DEFINITION = (
    "1 = a verified DEMO broker trade reached its first target and its stored "
    "broker-reported net realized R is positive; 0 = stop first, or a target "
    "whose net broker result is not positive. Only TARGET_REACHED and "
    "STOP_REACHED are labelled. SIMULATED, missing-environment, and other-source "
    "rows are excluded. Features are the original stored prediction vector."
)


def build(
    observations_dir: Path,
    output_dir: Path,
    *,
    execution_assumptions_version: str = EXECUTION_ASSUMPTIONS_VERSION,
) -> Path:
    if execution_assumptions_version != BROKER_EXECUTION_ASSUMPTIONS_VERSION:
        raise ValueError("Broker demo datasets require broker-demo-exec-1.0.0")
    return build_observations(
        observations_dir,
        output_dir,
        evidence_source=EVIDENCE_SOURCE,
        execution_environment="DEMO",
        execution_assumptions_version=execution_assumptions_version,
        label_definition=LABEL_DEFINITION,
        sampling_mode="stored-demo-broker-observations",
        display_name="broker-demo",
    )

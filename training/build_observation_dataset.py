"""Build supervised datasets from stored observation vectors.

The core consumes the existing full-feature observation schema, applies the
source-specific provenance and label rules without recomputing features, and
writes deterministic gzip datasets plus registry metadata. Source-specific
wrappers choose the evidence, execution environment and public definitions.
"""

from __future__ import annotations

import gzip
import json
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from app.config import get_settings
from app.evaluation.dataset_quality import assess_dataset_quality
from app.independent.evidence_policy import EVIDENCE_POLICY_VERSION, qualifies_for_training
from app.independent.execution import (
    EXECUTION_ASSUMPTIONS_VERSION,
    is_decisive,
    verdict_to_label,
)
from app.independent.features import FEATURE_NAMES, FEATURE_SCHEMA, REQUIRED_FEATURES
from app.models import registry
from training.common import dataset_checksum, describe_partitions

BROKER_EXECUTION_ASSUMPTIONS_VERSION = "broker-demo-exec-1.0.0"


def _eligible(obs: dict, evidence_source: str, execution_environment: str | None) -> bool:
    if obs.get("evidenceSource") != evidence_source:
        return False
    if evidence_source == "BROKER_DEMO_TRADE":
        return obs.get("executionEnvironment") == "DEMO" and execution_environment == "DEMO"
    return obs.get("executionEnvironment") is None and execution_environment is None


def _label(obs: dict, evidence_source: str) -> int | None:
    status = str(obs.get("status", ""))
    cost_r = obs.get("costAdjustedRealizedR")
    if not is_decisive(status) or cost_r is None:
        return None
    if evidence_source == "BROKER_DEMO_TRADE":
        return int(status == "TARGET_REACHED" and float(cost_r) > 0)
    return verdict_to_label(status, float(cost_r))


def _load_observations(
    observations_dir: Path,
    *,
    evidence_source: str,
    execution_assumptions_version: str,
) -> tuple[list[dict], str, list[str]]:
    observations: list[dict] = []
    version = execution_assumptions_version
    skipped: list[str] = []
    files = sorted(observations_dir.glob("observations-*.json"))
    if not files:
        return [], version, [f"No observation exports found in {observations_dir}"]
    for path in files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            skipped.append(f"{path.name}: {error}")
            continue
        batch_version = payload.get("executionAssumptionsVersion")
        if evidence_source == "BROKER_DEMO_TRADE":
            if batch_version != BROKER_EXECUTION_ASSUMPTIONS_VERSION:
                raise ValueError(
                    f"{path.name}: broker execution assumptions version must be "
                    f"{BROKER_EXECUTION_ASSUMPTIONS_VERSION!r}, got {batch_version!r}"
                )
            version = BROKER_EXECUTION_ASSUMPTIONS_VERSION
        else:
            version = batch_version or version
        observations.extend(payload.get("observations") or [])
    return observations, version, skipped


def _provenance(
    evidence_source: str,
    execution_environment: str | None,
    execution_assumptions_version: str,
) -> dict[str, object]:
    return {
        "evidenceSource": evidence_source,
        "executionEnvironment": execution_environment,
        "evidencePolicyVersion": EVIDENCE_POLICY_VERSION,
        "executionAssumptionsVersion": execution_assumptions_version,
    }


def build(
    observations_dir: Path,
    output_dir: Path,
    *,
    evidence_source: str,
    execution_environment: str | None,
    execution_assumptions_version: str,
    label_definition: str,
    sampling_mode: str,
    display_name: str,
) -> Path:
    if not qualifies_for_training(evidence_source, execution_environment):
        raise ValueError(
            f"Evidence source {evidence_source!r} with execution environment "
            f"{execution_environment!r} is not eligible for training"
        )
    if (
        evidence_source == "BROKER_DEMO_TRADE"
        and execution_assumptions_version != BROKER_EXECUTION_ASSUMPTIONS_VERSION
    ):
        raise ValueError(
            "Broker execution assumptions version must be "
            f"{BROKER_EXECUTION_ASSUMPTIONS_VERSION!r}, got {execution_assumptions_version!r}"
        )

    settings = get_settings()
    provenance = _provenance(
        evidence_source, execution_environment, execution_assumptions_version
    )
    observations, batch_version, skipped_files = _load_observations(
        observations_dir,
        evidence_source=evidence_source,
        execution_assumptions_version=execution_assumptions_version,
    )
    provenance["executionAssumptionsVersion"] = batch_version
    if not observations:
        registry.record_failed_dataset({
            "modelFamily": "independent",
            **provenance,
            "featureSchemaVersion": FEATURE_SCHEMA,
            "labelDefinition": label_definition,
            "reason": f"No stored {display_name} observations were supplied",
            "observationsDir": str(observations_dir),
            "skippedFiles": skipped_files,
        })
        raise SystemExit(
            f"No stored {display_name} observations found in {observations_dir}."
        )

    rows: list[dict] = []
    seen_keys: set[tuple[str, str, str]] = set()
    exclusions: Counter[str] = Counter()
    feature_exclusions: Counter[str] = Counter()
    outcome_counts: Counter[str] = Counter()
    horizon_bounds: list[int] = []
    duplicates_suppressed = 0

    # Deterministic order: by signal time then prediction id, so a superseded
    # version of the same (pair, timeframe, signalTime) key is suppressed.
    ordered = sorted(
        observations,
        key=lambda o: (str(o.get("signalTime", "")), str(o.get("predictionId", ""))),
    )
    for obs in ordered:
        if obs.get("evidenceSource") != evidence_source:
            exclusions["source_mismatch"] += 1
            continue
        if not _eligible(obs, evidence_source, execution_environment):
            exclusions["ineligible_environment"] += 1
            continue
        pair = str(obs.get("pair", ""))
        timeframe = str(obs.get("timeframe", ""))
        signal_time = str(obs.get("signalTime", ""))
        key = (pair, timeframe, signal_time)
        if key in seen_keys:
            duplicates_suppressed += 1
            exclusions["duplicate_key"] += 1
            continue
        status = str(obs.get("status", ""))
        label = _label(obs, evidence_source)
        if label is None:
            if not is_decisive(status):
                exclusions[f"non_decisive:{status}"] += 1
            else:
                exclusions["no_cost_adjusted_verdict"] += 1
            continue
        if obs.get("featureSchemaVersion") != FEATURE_SCHEMA:
            exclusions["schema_mismatch"] += 1
            continue
        features = obs.get("features") or {}
        feature_provenance = obs.get("featureQuality") or {}
        absent = [name for name in FEATURE_NAMES if name not in features]
        unmeasured = [
            name for name in REQUIRED_FEATURES if feature_provenance.get(name) != "computed"
        ]
        if absent or unmeasured:
            for name in absent:
                feature_exclusions[f"missing:{name}"] += 1
            for name in unmeasured:
                feature_exclusions[f"fallback:{name}"] += 1
            exclusions["unmeasured_features"] += 1
            continue
        values = {name: float(features[name]) for name in FEATURE_NAMES}
        if not all(pd.notna(v) and abs(v) != float("inf") for v in values.values()):
            exclusions["non_finite_features"] += 1
            continue

        seen_keys.add(key)
        outcome_counts[status] += 1
        horizon_bounds.append(int(obs.get("horizonBars", 12)))
        row = {
            "pair": pair,
            "timeframe": timeframe,
            "signalTime": signal_time,
            "horizonBars": int(obs.get("horizonBars", 12)),
            "horizonMinutes": int(obs.get("horizonMinutes", 720)),
            "action": obs.get("action", "BUY"),
            "direction": obs.get("direction", "BUY"),
            "confidence": round(float(obs.get("confidence", 0.0)), 6),
            "bias": round(float(obs.get("bias", 0.0)), 6),
            "agreement": round(float(obs.get("agreement", 0.0)), 6),
            "regime": obs.get("regime", "unknown"),
            "entryPrice": obs.get("entryPrice"),
            "stopLoss": obs.get("stopLoss"),
            "target1": obs.get("target1"),
            "rewardRisk": obs.get("rewardRisk"),
            "label": label,
            "outcome": status,
            "barsToResolve": obs.get("barsToResolve"),
            "mfeR": obs.get("mfeR"),
            "maeR": obs.get("maeR"),
            **values,
        }
        rows.append(row)

    if not rows:
        registry.record_failed_dataset({
            "modelFamily": "independent",
            **provenance,
            "featureSchemaVersion": FEATURE_SCHEMA,
            "labelDefinition": label_definition,
            "reason": f"No labelled decisive {display_name} observations remained",
            "observationsDir": str(observations_dir),
            "supplied": len(observations),
            "exclusions": dict(exclusions.most_common()),
            "featureExclusions": dict(feature_exclusions.most_common()),
        })
        raise SystemExit(
            f"No labelled decisive {display_name} observations remained after exclusions."
        )

    dataset = pd.DataFrame(rows).sort_values("signalTime").reset_index(drop=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    version = f"dsi-{stamp}-{uuid.uuid4().hex}"
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{version}.csv.gz"
    # mtime=0 and no embedded filename keep identical datasets byte-identical.
    with path.open("xb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as handle:
        handle.write(dataset.to_csv(index=False).encode("utf-8"))

    label_counts = {str(k): int(v) for k, v in dataset["label"].value_counts().items()}
    exclusion_record = {
        "total": sum(exclusions.values()),
        "byReason": dict(exclusions.most_common()),
        "featureExclusions": dict(feature_exclusions.most_common()),
        "duplicatesSuppressed": duplicates_suppressed,
        "skippedFiles": skipped_files,
    }
    quality = assess_dataset_quality(
        dataset,
        feature_names=FEATURE_NAMES,
        dataset_feature_schema=FEATURE_SCHEMA,
        served_feature_schema=FEATURE_SCHEMA,
        label_counts=label_counts,
        exclusions=exclusion_record,
        min_samples=settings.train_min_samples,
        min_decisive=settings.train_min_decisive,
        duplicate_keys=("pair", "timeframe", "signalTime"),
        core_features=REQUIRED_FEATURES,
    )
    meta = {
        "version": version,
        "path": str(path.relative_to(settings.artifact_dir))
        if path.is_relative_to(settings.artifact_dir) else str(path),
        "modelFamily": "independent",
        "predictionSource": "INDEPENDENT_AI",
        **provenance,
        "sampleCount": int(len(dataset)),
        "decisiveCount": quality["decisiveCount"],
        "labelCounts": label_counts,
        "pairCount": int(dataset["pair"].nunique()),
        "pairs": sorted(dataset["pair"].unique().tolist()),
        "timeframes": sorted(dataset["timeframe"].unique().tolist()),
        "windowStart": str(dataset["signalTime"].iloc[0]),
        "windowEnd": str(dataset["signalTime"].iloc[-1]),
        "featureSchemaVersion": FEATURE_SCHEMA,
        "featureNames": list(FEATURE_NAMES),
        "labelDefinition": label_definition,
        "horizonBars": {"min": int(min(horizon_bounds)), "max": int(max(horizon_bounds)),
                        "note": "Each row carries the horizon its own decision produced."},
        "horizonMinutes": sorted(dataset["horizonMinutes"].unique().tolist()),
        "checksum": dataset_checksum(path),
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "sampling": {
            "mode": sampling_mode,
            "supplied": len(observations),
            "labelled": len(dataset),
            "duplicatesSuppressed": duplicates_suppressed,
            "recomputedFeatures": False,
            "replayedCandles": False,
        },
        "outcomeCounts": dict(outcome_counts),
        "exclusions": exclusion_record,
        "partitions": describe_partitions(dataset, 0),
        "qualityChecks": quality,
        "composition": _composition(dataset),
        "featureAudit": quality["featureAudit"],
    }
    meta_path = output_dir / f"{version}.meta.json"
    with meta_path.open("x", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
    registry.upsert_dataset({
        "version": version,
        "path": meta["path"],
        "sampleCount": meta["sampleCount"],
        "decisiveCount": meta["decisiveCount"],
        "pairCount": meta["pairCount"],
        "pairs": meta["pairs"],
        "timeframes": meta["timeframes"],
        "windowStart": meta["windowStart"],
        "windowEnd": meta["windowEnd"],
        "featureSchemaVersion": FEATURE_SCHEMA,
        "labelDefinition": label_definition,
        "labelCounts": label_counts,
        "modelFamily": "independent",
        "predictionSource": "INDEPENDENT_AI",
        **provenance,
        "checksum": meta["checksum"],
        "createdAt": meta["createdAt"],
        "qualityChecks": quality,
        "exclusions": exclusion_record,
        "partitions": meta["partitions"],
        "validatedAt": quality["validatedAt"],
    })
    print(f"{display_name} dataset {version}: {len(dataset)} samples, labels {label_counts}")
    print(f"dataset quality: {quality['status']} ({', '.join(quality['blockers']) or 'no blockers'})")
    return path


def _composition(dataset: pd.DataFrame) -> dict:
    def summary(group: pd.DataFrame) -> dict:
        return {
            "samples": int(len(group)),
            "labelCounts": {str(k): int(v) for k, v in group["label"].value_counts().items()},
            "windowStart": str(group["signalTime"].iloc[0]),
            "windowEnd": str(group["signalTime"].iloc[-1]),
        }

    dataset = dataset.copy()
    dataset["date"] = dataset["signalTime"].astype(str).str.slice(0, 10)
    return {
        "byTimeframe": {str(tf): summary(g) for tf, g in dataset.groupby("timeframe")},
        "byPair": {str(p): summary(g) for p, g in dataset.groupby("pair")},
        "byPairTimeframe": {f"{p}|{tf}": summary(g) for (p, tf), g in dataset.groupby(["pair", "timeframe"])},
        "byDate": {str(d): summary(g) for d, g in dataset.groupby("date")},
        "byRegime": {str(r): summary(g) for r, g in dataset.groupby("regime")},
    }

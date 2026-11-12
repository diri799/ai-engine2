"""Quality gates for versioned training datasets.

Every dataset builder records the same evidence so a dataset can be audited
without re-reading the CSV: schema, feature audit, label distribution,
exclusions and an explicit pass/fail summary. Training refuses a dataset whose
quality record is missing or failing; it never "repairs" one silently.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _feature_columns(dataset: pd.DataFrame, feature_names: Sequence[str]) -> list[str]:
    return [name for name in feature_names if name in dataset.columns]


def _duplicate_examples(dataset: pd.DataFrame, mask: pd.Series) -> list[dict[str, Any]]:
    if not bool(mask.any()):
        return []
    example_columns = [
        name
        for name in ("pair", "timeframe", "signalTime", "setupType", "direction")
        if name in dataset.columns
    ]
    examples = dataset.loc[mask, example_columns].head(5).to_dict(orient="records")
    return [{key: str(value) for key, value in row.items()} for row in examples]


def assess_dataset_quality(
    dataset: pd.DataFrame,
    *,
    feature_names: Sequence[str],
    dataset_feature_schema: str,
    served_feature_schema: str,
    label_counts: Mapping[str, int],
    exclusions: Mapping[str, Any],
    min_samples: int,
    min_decisive: int,
    duplicate_keys: Sequence[str],
    core_features: Sequence[str] = (),
) -> dict[str, Any]:
    """Return the recorded quality report for one dataset.

    The report is deliberately data, not a single boolean: the backend and the
    dashboard need to explain which check failed and why.
    """
    present_features = _feature_columns(dataset, feature_names)
    missing_features = [name for name in feature_names if name not in dataset.columns]

    feature_frame = dataset[present_features].apply(pd.to_numeric, errors="coerce")
    nan_counts = {
        name: int(feature_frame[name].isna().sum())
        for name in present_features
        if bool(feature_frame[name].isna().any())
    }
    infinite_counts = {
        name: int(np.isinf(feature_frame[name].to_numpy(dtype=float)).sum())
        for name in present_features
        if bool(np.isinf(feature_frame[name].to_numpy(dtype=float)).any())
    }
    constant_features = [
        name for name in present_features if dataset[name].nunique(dropna=False) <= 1
    ]

    duplicate_mask = dataset.duplicated(keep=False)
    duplicate_rows = int(dataset.duplicated().sum())
    duplicate_key_mask = (
        dataset.duplicated(subset=list(duplicate_keys), keep=False)
        if all(key in dataset.columns for key in duplicate_keys)
        else pd.Series([False] * len(dataset), index=dataset.index)
    )

    chronological = True
    if "signalTime" in dataset.columns and {"pair", "timeframe"}.issubset(dataset.columns):
        timestamps = pd.to_datetime(dataset["signalTime"], errors="coerce", utc=True)
        chronological = bool(timestamps.notna().all()) and bool(
            dataset.assign(_signalTime=timestamps)
            .groupby(["pair", "timeframe"])["_signalTime"]
            .apply(lambda values: values.is_monotonic_increasing)
            .all()
        )
    elif "signalTime" in dataset.columns:
        timestamps = pd.to_datetime(dataset["signalTime"], errors="coerce", utc=True)
        chronological = bool(timestamps.notna().all()) and bool(timestamps.is_monotonic_increasing)

    normalised_labels = {str(key): int(value) for key, value in label_counts.items()}
    label_classes = sorted(
        label for label, count in normalised_labels.items() if count > 0 and label in {"0", "1"}
    )
    decisive_count = sum(normalised_labels.get(label, 0) for label in ("0", "1"))
    exclusion_reasons = exclusions.get("byReason") if isinstance(exclusions, Mapping) else None
    all_zero_core = [
        name
        for name in core_features
        if name in dataset.columns
        and bool((pd.to_numeric(dataset[name], errors="coerce").fillna(0.0) == 0).all())
    ]

    checks = [
        {
            "key": "samples",
            "label": f"At least {min_samples} labelled samples",
            "passed": len(dataset) >= min_samples,
            "detail": f"{len(dataset)} labelled samples are present.",
        },
        {
            "key": "feature_schema",
            "label": "Dataset feature schema matches the served engine",
            "passed": dataset_feature_schema == served_feature_schema,
            "detail": (
                f"Dataset schema {dataset_feature_schema!r}; engine serves {served_feature_schema!r}."
            ),
        },
        {
            "key": "feature_columns",
            "label": "Every contract feature is present",
            "passed": not missing_features,
            "detail": (
                f"Missing features: {', '.join(missing_features)}."
                if missing_features
                else f"All {len(feature_names)} contract features are present."
            ),
        },
        {
            "key": "feature_finite",
            "label": "Features are finite (no NaN or infinity)",
            "passed": not nan_counts and not infinite_counts,
            "detail": (
                f"NaN counts: {nan_counts}; infinite counts: {infinite_counts}."
                if (nan_counts or infinite_counts)
                else 'Every feature value is finite.'
            ),
        },
        {
            "key": "feature_variation",
            "label": "The feature vector is not entirely constant",
            "passed": len(constant_features) < len(present_features) if present_features else False,
            "detail": (
                f"Constant features: {', '.join(constant_features)}."
                if constant_features
                else "Every feature varies."
            ),
        },
        {
            "key": "core_features_measured",
            "label": "Core price-derived features carry a non-zero signal",
            "passed": not all_zero_core,
            "detail": (
                f"All-zero core features: {', '.join(all_zero_core)}."
                if all_zero_core
                else "Every core feature varies around zero as expected."
            ),
        },
        {
            "key": "duplicate_rows",
            "label": "No duplicate observations",
            "passed": duplicate_rows == 0,
            "detail": f"{duplicate_rows} fully duplicated row(s) were found.",
        },
        {
            "key": "duplicate_keys",
            "label": "No duplicate observation keys",
            "passed": int(duplicate_key_mask.sum()) == 0,
            "detail": (
                f"{int(duplicate_key_mask.sum())} row(s) reuse a key "
                f"({', '.join(duplicate_keys)})."
            ),
        },
        {
            "key": "chronological",
            "label": "Observations are chronological inside every series",
            "passed": chronological,
            "detail": (
                "Signal timestamps increase inside every pair/timeframe series."
                if chronological
                else "At least one series has missing or out-of-order signal timestamps."
            ),
        },
        {
            "key": "label_classes",
            "label": "Both label classes are present",
            "passed": label_classes == ["0", "1"],
            "detail": f"Label classes present: {label_classes or 'none'}.",
        },
        {
            "key": "decisive_count",
            "label": f"At least {min_decisive} decisive labels",
            "passed": decisive_count >= min_decisive,
            "detail": f"{decisive_count} labelled target/stop observations are present.",
        },
        {
            "key": "exclusions_recorded",
            "label": "Exclusions are recorded with reasons",
            "passed": isinstance(exclusion_reasons, Mapping) and len(exclusion_reasons) > 0,
            "detail": (
                f"Exclusion reasons: {dict(exclusion_reasons)}."
                if isinstance(exclusion_reasons, Mapping) and exclusion_reasons
                else "The dataset has no exclusion ledger with reasons."
            ),
        },
    ]

    failed = [check["key"] for check in checks if not check["passed"]]
    return {
        "status": "PASS" if not failed else "FAIL",
        "checks": checks,
        "blockers": failed,
        "featureSchemaVersion": dataset_feature_schema,
        "servedFeatureSchemaVersion": served_feature_schema,
        "labelCounts": normalised_labels,
        "decisiveCount": decisive_count,
        "duplicateRows": duplicate_rows,
        "duplicateKeys": int(duplicate_key_mask.sum()),
        "duplicateExamples": _duplicate_examples(dataset, duplicate_mask),
        "featureAudit": {
            "nanCounts": nan_counts,
            "infiniteCounts": infinite_counts,
            "constantFeatures": constant_features,
            "allZeroCoreFeatures": all_zero_core,
            "allFinite": not nan_counts and not infinite_counts,
        },
        "exclusions": dict(exclusions),
        "minSamples": min_samples,
        "minDecisive": min_decisive,
        "validatedAt": _iso_now(),
    }


def _file_checksum(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_validated_dataset(
    meta: Mapping[str, Any],
    *,
    expected_feature_schema: str,
    path: Path | None = None,
) -> None:
    """Refuse to train on a dataset without a passing, intact quality record."""
    if meta.get("featureSchemaVersion") != expected_feature_schema:
        raise SystemExit(
            f"Dataset feature schema {meta.get('featureSchemaVersion')!r} does not match "
            f"{expected_feature_schema!r}; rebuild it with the current feature builder."
        )
    quality = meta.get("qualityChecks")
    if not isinstance(quality, Mapping):
        raise SystemExit(
            "Dataset has no quality-check record; rebuild it with the current dataset builder."
        )
    if quality.get("status") != "PASS":
        blockers = quality.get("blockers")
        detail = ", ".join(str(item) for item in blockers) if isinstance(blockers, list) else "unknown"
        raise SystemExit(
            f"Dataset failed its quality checks ({detail}); rebuild it before training."
        )
    if path is not None:
        recorded = meta.get("checksum")
        if not isinstance(recorded, str) or _file_checksum(path) != recorded:
            raise SystemExit(
                "Dataset checksum does not match its metadata; rebuild it before training."
            )

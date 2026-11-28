# Broker-demo training and provenance

This guide describes the engine-side `broker_demo` training path. The engine
accepts stored observations from the authenticated backend, builds a separate
broker-demo dataset, trains a candidate and registers evaluation provenance. It
does not place orders and it does not activate a candidate automatically.

## Policy constants

| Constant | Value | Source |
|---|---|---|
| Evidence policy | `evidence-policy-1.1.0` | [evidence_policy.py](../app/independent/evidence_policy.py) |
| Broker execution assumptions | `broker-demo-exec-1.0.0` | [build_observation_dataset.py](../training/build_observation_dataset.py), [registry.py](../app/models/registry.py) |
| Broker source | `BROKER_DEMO_TRADE` | [evidence_policy.py](../app/independent/evidence_policy.py) |
| Required environment | `DEMO` | [evidence_policy.py](../app/independent/evidence_policy.py) |

`BROKER_DEMO_TRADE` qualifies only with exact `DEMO`. `SIMULATED`, null,
`REAL` and unknown environments fail closed. Live-paper and real-user evidence
still require a null execution environment. Historical backtests remain
research-only. Sources: [evidence policy](../app/independent/evidence_policy.py),
[policy tests](../tests/test_evidence_policy.py).

## Authenticated request contract

The backend calls:

```http
POST /internal/v1/training/runs
X-Service-Token: <shared service token>
Content-Type: application/json
```

Relevant request fields are:

| Field | Broker-demo requirement |
|---|---|
| `runId` | Unique idempotency key. |
| `family` | `independent`. |
| `source` | `broker_demo`. |
| `observations` | Non-empty stored observation list. |
| `executionAssumptionsVersion` | Exactly `broker-demo-exec-1.0.0`. |
| `modelType` / `seed` | Forwarded to the existing trainer configuration. |

Every observation must match the requested source and pass
`qualifies_for_training`. Broker rows require `evidenceSource:
"BROKER_DEMO_TRADE"` and `executionEnvironment: "DEMO"`. A broker batch
submitted as `live_paper`, a wrong-source row, a noncanonical execution version,
or a SIMULATED/missing/unknown environment is rejected before durable job
creation. Sources: [training API](../app/api/training.py),
[broker API tests](../tests/test_training_api_broker_demo.py),
[security tests](../tests/test_broker_learning_security.py).

### Trust boundary

The service token authenticates the backend claim; it is not a cryptographic
attestation of market origin. The engine can reject incoherent provenance, but
it cannot detect a token holder that rewrites source, environment, version,
features and outcomes coherently. Do not represent these checks as independent
market verification. Source: [security-suite limitation](../tests/test_broker_learning_security.py).

## Dataset construction

The broker wrapper delegates to the shared observation-dataset core. Eligible
rows have exact broker source and DEMO environment, decisive status
`TARGET_REACHED` or `STOP_REACHED`, non-null cost-adjusted realized R, the exact
feature schema, all required feature names, `computed` feature provenance and
finite numeric values.

The builder:

- Retains the original stored feature vector.
- Never recomputes features or replays candles.
- Deduplicates by `(pair, timeframe, signalTime)` deterministically.
- Labels `1` only for first-target completion with positive stored net R.
- Labels `0` for stop-first or target with non-positive net R.
- Excludes SIMULATED, missing-environment, wrong-source, unresolved and other
  ineligible rows.
- Keeps broker and live-paper datasets separate.

Dataset metadata records policy version, source, environment, execution
assumptions, feature schema/names, label definition, sampling, exclusions,
duplicates and quality/composition counts. An all-ineligible batch fails
without creating a successful dataset. Sources:
[shared builder](../training/build_observation_dataset.py),
[broker wrapper](../training/build_broker_demo_dataset.py),
[builder tests](../tests/test_build_broker_demo_dataset.py).

## Durable jobs and restart behavior

Accepted runs return `202`. The job is created with `QUEUED` status before its
worker starts, so the response can race to `BUILDING` or a later terminal state.
Job state is written under
`training-runs/<runId>.json` using a temporary file followed by `os.replace`.
Duplicate run IDs are idempotent; a second active run is refused with `409`.
Builder/trainer failures persist as `FAILED` rather than disappearing.

At startup, persisted non-terminal runs are reconciled to `FAILED` with an
explicit interrupted-run message. Reconciliation is idempotent. Interrupted
work is never reported complete, and cancellation remains cooperative before
fit begins. Sources: [training API](../app/api/training.py),
[API tests](../tests/test_training_api.py),
[broker API tests](../tests/test_training_api_broker_demo.py).

## Trainer and artifact provenance

The trainer copies dataset provenance into:

- Joblib artifact keys `evidence_source`, `execution_environment` and
  `execution_assumptions_version`.
- CamelCase registry, evaluation, report and result structures.

Registry response schemas retain the fields, including explicit null legacy
provenance. Sources: [train_independent.py](../training/train_independent.py),
[registry response schema](../app/data/schemas.py),
[trainer provenance tests](../tests/test_train_independent_beats_active.py),
[registry response tests](../tests/test_registry_response.py).

## Activation is a separate fail-closed decision

Training registers a candidate only. Broker activation additionally requires:

1. Registry evidence source `BROKER_DEMO_TRADE` and environment `DEMO`.
2. A linked dataset with matching source and environment.
3. Canonical `broker-demo-exec-1.0.0` on model and dataset.
4. A readable artifact path that resolves under `artifact_dir`.
5. Artifact-internal provenance matching the registry entry.
6. Feature-schema compatibility.
7. All unchanged promotion gates:

```text
enoughSamples, auc, aucConfidence, brier, brierSkill, calibration,
selectivePrecision, beatsBaseline, walkForward, walkForwardStability,
sliceIntegrity, beatsActive, activationSupported
```

Missing or malformed dataset links, duplicate matching datasets, provenance
mismatch, path escape, unreadable artifact and registry/artifact mismatch make
the candidate ineligible even when every statistical gate passes.
`activation_assessment()` evaluates without changing active state;
`set_active()` raises on refusal and writes no activation history. Sources:
[registry.py](../app/models/registry.py),
[activation tests](../tests/test_activation_policy.py),
[security tests](../tests/test_broker_learning_security.py).

## Local verification

Run the complete engine suite from the repository root:

```bash
cd "/Users/deweyagomo/Documents/Qoder/2026-10-28/efb6407a/ai-engine2"
python3 -m pytest -o addopts='' -q
```

Run focused broker coverage with:

```bash
python3 -m pytest -o addopts='' -q \
  tests/test_evidence_policy.py \
  tests/test_build_broker_demo_dataset.py \
  tests/test_training_api_broker_demo.py \
  tests/test_broker_learning_security.py \
  tests/test_activation_policy.py \
  tests/test_train_independent_beats_active.py \
  tests/test_registry_response.py
```

The `-o addopts=''` override makes the test count explicit despite the project's
quiet defaults. Test paths and configuration: [pyproject.toml](../pyproject.toml).
Use only synthetic, test-only observations in a disposable test stack; never
use policy fixtures to fill market history or production artifacts.

"""Restore engine model state from the backend's Neon-backed snapshot."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from urllib.error import HTTPError

import pytest

from app.config import get_settings
from app.models import state_store

TOKEN = "test-service-token"
BACKEND_URL = "http://backend.test"
REGISTRY_ID = "11111111-1111-4111-8111-111111111111"
ARTIFACT_ID = "22222222-2222-4222-8222-222222222222"
ARTIFACT_PATH = "models/t-1.joblib"


class FakeResponse:
    def __init__(self, body: bytes, headers: dict[str, str] | None = None) -> None:
        self._body = body
        self.headers = {key.lower(): value for key, value in (headers or {}).items()}

    def read(self, amount: int = -1) -> bytes:
        if amount is None or amount < 0:
            data = self._body
            self._body = b""
            return data
        data = self._body[:amount]
        self._body = self._body[amount:]
        return data

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *_: object) -> None:
        return None


@pytest.fixture
def restore_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    target = tmp_path / "artifacts"
    target.mkdir()
    monkeypatch.setenv("ARTIFACT_DIR", str(target))
    monkeypatch.setenv("SERVICE_TOKEN", TOKEN)
    monkeypatch.setenv("BACKEND_URL", f"{BACKEND_URL}/")
    get_settings.cache_clear()
    yield target
    get_settings.cache_clear()


def _snapshot() -> tuple[bytes, bytes, dict[str, object]]:
    registry = {
        "activeVersion": "t-1",
        "activeTechnique": "t-1",
        "activeIndependent": None,
        "models": [{"version": "t-1", "artifactPath": ARTIFACT_PATH}],
        "datasets": [],
        "datasetFailures": [],
        "history": [{"id": "event-1", "toVersion": "t-1"}],
    }
    registry_bytes = json.dumps(registry, sort_keys=True).encode()
    artifact_bytes = b"fixture-artifact-bytes"
    manifest = {
        "snapshot": {
            "registry": {
                "id": REGISTRY_ID,
                "path": "registry.json",
                "contentType": "application/json",
                "sha256": hashlib.sha256(registry_bytes).hexdigest(),
                "sizeBytes": len(registry_bytes),
                "updatedAt": "2026-12-31T00:00:00.000Z",
            },
            "artifacts": [
                {
                    "id": ARTIFACT_ID,
                    "path": ARTIFACT_PATH,
                    "contentType": "application/octet-stream",
                    "sha256": hashlib.sha256(artifact_bytes).hexdigest(),
                    "sizeBytes": len(artifact_bytes),
                }
            ],
            "updatedAt": "2026-12-31T00:00:00.000Z",
        }
    }
    return registry_bytes, artifact_bytes, manifest


def _install_http(
    monkeypatch: pytest.MonkeyPatch,
    manifest: dict[str, object],
    registry_bytes: bytes,
    artifact_bytes: bytes,
    *,
    manifest_error: Exception | None = None,
    artifact_error: Exception | None = None,
    artifact_headers: dict[str, str] | None = None,
) -> list[tuple[str, dict[str, str]]]:
    calls: list[tuple[str, dict[str, str]]] = []

    def fake_urlopen(request, timeout=None):
        calls.append(
            (request.full_url, {key.lower(): value for key, value in request.header_items()})
        )
        url = request.full_url
        if url == f"{BACKEND_URL}/api/v1/internal/model-state/manifest":
            if manifest_error is not None:
                raise manifest_error
            return FakeResponse(json.dumps(manifest).encode(), {"content-type": "application/json"})
        if url == f"{BACKEND_URL}/api/v1/internal/model-state/artifacts/{REGISTRY_ID}":
            return FakeResponse(
                registry_bytes,
                {
                    "content-type": "application/json",
                    "x-artifact-sha256": hashlib.sha256(registry_bytes).hexdigest(),
                },
            )
        if url == f"{BACKEND_URL}/api/v1/internal/model-state/artifacts/{ARTIFACT_ID}":
            if artifact_error is not None:
                raise artifact_error
            return FakeResponse(
                artifact_bytes,
                artifact_headers
                if artifact_headers is not None
                else {
                    "content-type": "application/octet-stream",
                    "x-artifact-sha256": hashlib.sha256(artifact_bytes).hexdigest(),
                },
            )
        raise HTTPError(url, 404, "not found", {}, None)

    monkeypatch.setattr(state_store, "urlopen", fake_urlopen)
    return calls


def test_restore_is_a_no_op_without_backend_url(
    restore_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BACKEND_URL", raising=False)
    get_settings.cache_clear()
    existing = restore_env / "registry.json"
    existing.write_text('{"activeVersion": "local"}', encoding="utf-8")
    calls: list[str] = []
    monkeypatch.setattr(state_store, "urlopen", lambda *a, **k: calls.append("called"))

    result = state_store.restore_model_state()

    assert result["status"] == "not-configured"
    assert calls == []
    assert existing.read_text(encoding="utf-8") == '{"activeVersion": "local"}'


def test_restore_preserves_local_state_when_no_snapshot_exists(
    restore_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_http(monkeypatch, {"snapshot": None}, b"", b"")
    existing = restore_env / "registry.json"
    existing.write_text('{"activeVersion": "local"}', encoding="utf-8")

    result = state_store.restore_model_state()

    assert result["status"] == "no-snapshot"
    assert existing.read_text(encoding="utf-8") == '{"activeVersion": "local"}'


def test_restore_downloads_and_publishes_artifacts_then_registry_last(
    restore_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry_bytes, artifact_bytes, manifest = _snapshot()
    calls = _install_http(monkeypatch, manifest, registry_bytes, artifact_bytes)
    replaces: list[Path] = []
    real_replace = os.replace

    def tracking_replace(source, destination):
        replaces.append(Path(destination))
        real_replace(source, destination)

    monkeypatch.setattr(state_store.os, "replace", tracking_replace)

    result = state_store.restore_model_state()

    assert result["status"] == "restored"
    assert (restore_env / "registry.json").read_bytes() == registry_bytes
    assert (restore_env / ARTIFACT_PATH).read_bytes() == artifact_bytes
    assert [path.name for path in replaces] == ["t-1.joblib", "registry.json"]
    assert calls[0][0] == f"{BACKEND_URL}/api/v1/internal/model-state/manifest"
    assert all(headers.get("x-service-token") == TOKEN for _, headers in calls)
    assert not list(restore_env.rglob("*.tmp"))


def test_restore_rejects_a_checksum_mismatch_and_publishes_nothing(
    restore_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry_bytes, artifact_bytes, manifest = _snapshot()
    snapshot = manifest["snapshot"]
    assert isinstance(snapshot, dict)
    artifacts = snapshot["artifacts"]
    assert isinstance(artifacts, list)
    artifacts[0]["sha256"] = "0" * 64
    _install_http(monkeypatch, manifest, registry_bytes, artifact_bytes)
    existing = restore_env / "registry.json"
    existing.write_text('{"activeVersion": "old"}', encoding="utf-8")
    old_artifact = restore_env / ARTIFACT_PATH
    old_artifact.parent.mkdir(parents=True)
    old_artifact.write_bytes(b"old-artifact")

    result = state_store.restore_model_state()

    assert result["status"] == "failed"
    assert "checksum" in str(result["error"]).lower() or "sha" in str(result["error"]).lower()
    assert existing.read_text(encoding="utf-8") == '{"activeVersion": "old"}'
    assert old_artifact.read_bytes() == b"old-artifact"
    assert not list(restore_env.rglob("*.tmp"))


@pytest.mark.parametrize(
    "bad_path",
    [
        "../outside.joblib",
        "models/../outside.joblib",
        "models/./t-1.joblib",
        "/tmp/absolute.joblib",
        "models\\t-1.joblib",
        "datasets/t-1.joblib",
        "models//t-1.joblib",
        "models/",
    ],
)
def test_restore_rejects_unsafe_artifact_paths_before_downloading(
    restore_env: Path, monkeypatch: pytest.MonkeyPatch, bad_path: str
) -> None:
    registry_bytes, artifact_bytes, manifest = _snapshot()
    snapshot = manifest["snapshot"]
    assert isinstance(snapshot, dict)
    artifacts = snapshot["artifacts"]
    assert isinstance(artifacts, list)
    artifacts[0]["path"] = bad_path
    calls = _install_http(monkeypatch, manifest, registry_bytes, artifact_bytes)

    result = state_store.restore_model_state()

    assert result["status"] == "failed"
    assert len(calls) == 1  # manifest only; nothing downloaded
    assert not (restore_env / "registry.json").exists()
    assert not list(restore_env.rglob("*.tmp"))


def test_restore_rejects_a_registry_reference_missing_from_the_manifest(
    restore_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry_bytes, artifact_bytes, manifest = _snapshot()
    snapshot = manifest["snapshot"]
    assert isinstance(snapshot, dict)
    snapshot["artifacts"] = []
    _install_http(monkeypatch, manifest, registry_bytes, artifact_bytes)

    result = state_store.restore_model_state()

    assert result["status"] == "failed"
    assert not (restore_env / "registry.json").exists()
    assert not (restore_env / ARTIFACT_PATH).exists()


def test_restore_rejects_an_artifact_over_the_size_cap_before_downloading(
    restore_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry_bytes, artifact_bytes, manifest = _snapshot()
    snapshot = manifest["snapshot"]
    assert isinstance(snapshot, dict)
    artifacts = snapshot["artifacts"]
    assert isinstance(artifacts, list)
    artifacts[0]["sizeBytes"] = 32 * 1024 * 1024 + 1
    calls = _install_http(monkeypatch, manifest, registry_bytes, artifact_bytes)

    result = state_store.restore_model_state()

    assert result["status"] == "failed"
    assert len(calls) == 1
    assert not (restore_env / "registry.json").exists()


def test_restore_fails_closed_on_a_missing_artifact_response(
    restore_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry_bytes, artifact_bytes, manifest = _snapshot()
    url = f"{BACKEND_URL}/api/v1/internal/model-state/artifacts/{ARTIFACT_ID}"
    _install_http(
        monkeypatch,
        manifest,
        registry_bytes,
        artifact_bytes,
        artifact_error=HTTPError(url, 404, "not found", {}, None),
    )

    result = state_store.restore_model_state()

    assert result["status"] == "failed"
    assert not (restore_env / "registry.json").exists()
    assert not (restore_env / ARTIFACT_PATH).exists()
    assert not list(restore_env.rglob("*.tmp"))


def test_restore_fails_closed_on_http_manifest_failure_without_leaking_the_token(
    restore_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry_bytes, artifact_bytes, manifest = _snapshot()
    url = f"{BACKEND_URL}/api/v1/internal/model-state/manifest"
    _install_http(
        monkeypatch,
        manifest,
        registry_bytes,
        artifact_bytes,
        manifest_error=HTTPError(url, 503, f"unavailable {TOKEN}", {}, None),
    )

    result = state_store.restore_model_state()

    assert result["status"] == "failed"
    assert TOKEN not in json.dumps(result)
    assert not (restore_env / "registry.json").exists()


def test_restore_fails_closed_on_timeout(
    restore_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry_bytes, artifact_bytes, manifest = _snapshot()
    _install_http(
        monkeypatch,
        manifest,
        registry_bytes,
        artifact_bytes,
        manifest_error=TimeoutError("timed out"),
    )

    result = state_store.restore_model_state()

    assert result["status"] == "failed"
    assert not (restore_env / "registry.json").exists()


def test_restore_removes_temp_files_and_publishes_nothing_on_write_failure(
    restore_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry_bytes, artifact_bytes, manifest = _snapshot()
    _install_http(monkeypatch, manifest, registry_bytes, artifact_bytes)
    existing = restore_env / "registry.json"
    existing.write_text('{"activeVersion": "old"}', encoding="utf-8")

    def fail_fsync(_fd: int) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(state_store.os, "fsync", fail_fsync)

    result = state_store.restore_model_state()

    assert result["status"] == "failed"
    assert existing.read_text(encoding="utf-8") == '{"activeVersion": "old"}'
    assert not (restore_env / ARTIFACT_PATH).exists()
    assert not list(restore_env.rglob("*.tmp"))


def test_restore_rejects_invalid_registry_json(
    restore_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, artifact_bytes, manifest = _snapshot()
    bad_registry = b"not json"
    snapshot = manifest["snapshot"]
    assert isinstance(snapshot, dict)
    registry_meta = snapshot["registry"]
    assert isinstance(registry_meta, dict)
    registry_meta["sha256"] = hashlib.sha256(bad_registry).hexdigest()
    registry_meta["sizeBytes"] = len(bad_registry)
    _install_http(monkeypatch, manifest, bad_registry, artifact_bytes)

    result = state_store.restore_model_state()

    assert result["status"] == "failed"
    assert not (restore_env / "registry.json").exists()
    assert not (restore_env / ARTIFACT_PATH).exists()


def test_lifespan_restores_state_after_reconciling_runs_and_before_loading_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient

    from app import main

    order: list[str] = []
    monkeypatch.setattr(
        main.training,
        "reconcile_interrupted_runs",
        lambda: order.append("reconcile") or 0,
    )
    monkeypatch.setattr(
        main,
        "restore_model_state",
        lambda: order.append("restore") or {"status": "no-snapshot"},
    )
    def fake_load() -> None:
        main.model_service._loaded = True
        order.append("load")

    monkeypatch.setattr(main.model_service, "load", fake_load)

    with TestClient(main.app):
        pass

    assert order == ["reconcile", "restore", "load"]

"""Durable engine model-state restore from the backend's snapshot store.

The engine's own disk is ephemeral on the hosted instance, so the backend keeps
the raw registry and referenced model artifacts in PostgreSQL. Startup restores
them before the inference service loads anything. Restore is fail-closed: a
checksum, validation, download or write failure publishes nothing and leaves
the engine running without an active model.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

from app.config import Settings, get_settings

MAX_MANIFEST_BYTES = 1024 * 1024
MAX_REGISTRY_BYTES = 5 * 1024 * 1024
MAX_ARTIFACT_BYTES = 32 * 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024
RESTORE_TIMEOUT_SECONDS = 15
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


class StateRestoreError(Exception):
    """A validation or transport failure that must abort the restore."""


def safe_artifact_path(value: Any) -> str | None:
    """Return the normalized relative path under ``models/`` or ``None``."""
    if not isinstance(value, str) or not value or len(value) > 512:
        return None
    if "\\" in value or "\x00" in value or value.startswith("/"):
        return None
    segments = value.split("/")
    if len(segments) < 2 or segments[0] != "models":
        return None
    if any(segment in {"", ".", ".."} for segment in segments):
        return None
    return value


def _header(response: Any, name: str) -> str | None:
    headers = getattr(response, "headers", None)
    if headers is not None and hasattr(headers, "get"):
        value = headers.get(name)
        if value is not None:
            return str(value)
        lower = name.lower()
        for key, item in headers.items() if hasattr(headers, "items") else ():
            if str(key).lower() == lower:
                return str(item)
    getheader = getattr(response, "getheader", None)
    if callable(getheader):
        value = getheader(name)
        return str(value) if value is not None else None
    return None


def _sanitize(message: str, settings: Settings) -> str:
    if settings.service_token:
        message = message.replace(settings.service_token, "[redacted]")
    return message[:500]


def _get_bytes(
    url: str,
    settings: Settings,
    max_bytes: int,
    *,
    label: str,
) -> tuple[bytes, dict[str, str | None]]:
    request = Request(
        url,
        headers={"x-service-token": settings.service_token},
        method="GET",
    )
    with urlopen(request, timeout=RESTORE_TIMEOUT_SECONDS) as response:
        length_header = _header(response, "content-length")
        if length_header is not None:
            try:
                declared = int(length_header)
            except ValueError as error:
                raise StateRestoreError(f"{label} returned an invalid Content-Length") from error
            if declared > max_bytes:
                raise StateRestoreError(f"{label} exceeds the size limit")
        chunks: list[bytes] = []
        total = 0
        while True:
            limit = min(65536, max_bytes + 1 - total)
            if limit <= 0:
                raise StateRestoreError(f"{label} exceeds the size limit")
            chunk = response.read(limit)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise StateRestoreError(f"{label} exceeds the size limit")
            chunks.append(chunk)
        headers = {
            "sha256": _header(response, "x-artifact-sha256"),
            "path": _header(response, "x-artifact-path"),
        }
    return b"".join(chunks), headers


def _snapshot_entry(
    value: Any,
    *,
    label: str,
    path: str,
    max_bytes: int,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise StateRestoreError(f"{label} metadata is invalid")
    identifier = value.get("id")
    if not isinstance(identifier, str) or not _ID_RE.fullmatch(identifier):
        raise StateRestoreError(f"{label} id is invalid")
    sha = value.get("sha256")
    if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
        raise StateRestoreError(f"{label} checksum metadata is invalid")
    size = value.get("sizeBytes")
    if type(size) is not int or size < 0:
        raise StateRestoreError(f"{label} size metadata is invalid")
    if size > max_bytes:
        raise StateRestoreError(f"{label} exceeds the size limit")
    return {"id": identifier, "path": path, "sha256": sha.lower(), "sizeBytes": size}


def _artifact_url(settings: Settings, identifier: str) -> str:
    assert settings.backend_url is not None
    return (
        f"{settings.backend_url}/api/v1/internal/model-state/artifacts/"
        f"{quote(identifier, safe='')}"
    )


def _download(
    settings: Settings,
    entry: dict[str, Any],
    *,
    max_bytes: int,
    label: str,
) -> bytes:
    data, headers = _get_bytes(
        _artifact_url(settings, entry["id"]),
        settings,
        max_bytes,
        label=label,
    )
    if len(data) != entry["sizeBytes"]:
        raise StateRestoreError(f"{label} size does not match the manifest")
    digest = hashlib.sha256(data).hexdigest()
    if digest != entry["sha256"]:
        raise StateRestoreError(f"{label} checksum does not match the manifest")
    header_sha = headers.get("sha256")
    if header_sha is not None and header_sha.lower() != entry["sha256"]:
        raise StateRestoreError(f"{label} checksum header does not match the manifest")
    header_path = headers.get("path")
    if header_path is not None and header_path != entry["path"]:
        raise StateRestoreError(f"{label} path header does not match the manifest")
    return data


def _target_path(artifact_dir: Path, relative: str) -> Path:
    root = artifact_dir.resolve()
    models_root = (root / "models").resolve()
    models_root.mkdir(parents=True, exist_ok=True)
    target = (root / relative).resolve()
    try:
        target.relative_to(models_root)
    except ValueError as error:
        raise StateRestoreError("artifact path escapes the models directory") from error
    return target


def _write_temp(target: Path, data: bytes) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def _restore(settings: Settings) -> dict[str, object]:
    assert settings.backend_url is not None
    if not settings.service_token:
        raise StateRestoreError("service token is not configured")

    manifest_url = f"{settings.backend_url}/api/v1/internal/model-state/manifest"
    manifest_bytes, _ = _get_bytes(
        manifest_url,
        settings,
        MAX_MANIFEST_BYTES,
        label="model-state manifest",
    )
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise StateRestoreError("model-state manifest is not valid JSON") from error
    if not isinstance(manifest, dict):
        raise StateRestoreError("model-state manifest is invalid")
    snapshot = manifest.get("snapshot")
    if snapshot is None:
        return {"status": "no-snapshot"}
    if not isinstance(snapshot, dict):
        raise StateRestoreError("model-state snapshot is invalid")

    registry_meta = snapshot.get("registry")
    artifacts_meta = snapshot.get("artifacts")
    if not isinstance(registry_meta, dict) or not isinstance(artifacts_meta, list):
        raise StateRestoreError("model-state snapshot is incomplete")
    if registry_meta.get("path") != "registry.json":
        raise StateRestoreError("snapshot registry path is invalid")
    registry_entry = _snapshot_entry(
        {**registry_meta, "path": "registry.json"},
        label="registry",
        path="registry.json",
        max_bytes=MAX_REGISTRY_BYTES,
    )

    artifact_entries: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    seen_ids: set[str] = set()
    for item in artifacts_meta:
        if not isinstance(item, dict):
            raise StateRestoreError("artifact metadata is invalid")
        relative = safe_artifact_path(item.get("path"))
        if relative is None:
            raise StateRestoreError("artifact metadata has an unsafe path")
        entry = _snapshot_entry(
            item,
            label="artifact",
            path=relative,
            max_bytes=MAX_ARTIFACT_BYTES,
        )
        if relative in seen_paths or entry["id"] in seen_ids:
            raise StateRestoreError("artifact metadata contains duplicates")
        seen_paths.add(relative)
        seen_ids.add(entry["id"])
        artifact_entries.append(entry)

    total_bytes = registry_entry["sizeBytes"] + sum(
        entry["sizeBytes"] for entry in artifact_entries
    )
    if total_bytes > MAX_TOTAL_BYTES:
        raise StateRestoreError("snapshot exceeds the total size limit")

    registry_bytes = _download(
        settings,
        registry_entry,
        max_bytes=MAX_REGISTRY_BYTES,
        label="registry",
    )
    try:
        registry_data = json.loads(registry_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise StateRestoreError("registry is not valid JSON") from error
    if not isinstance(registry_data, dict):
        raise StateRestoreError("registry content is invalid")
    models = registry_data.get("models", [])
    if not isinstance(models, list):
        raise StateRestoreError("registry models are invalid")
    for model in models:
        if not isinstance(model, dict):
            raise StateRestoreError("registry model entry is invalid")
        referenced = safe_artifact_path(model.get("artifactPath"))
        if referenced is None or referenced not in seen_paths:
            raise StateRestoreError("registry references an artifact missing from the snapshot")

    downloaded: list[tuple[str, bytes]] = []
    for entry in artifact_entries:
        data = _download(
            settings,
            entry,
            max_bytes=MAX_ARTIFACT_BYTES,
            label=f"artifact {entry['path']}",
        )
        downloaded.append((entry["path"], data))

    # Stage every file as a unique temp in its target directory before any
    # publish. The registry is replaced last so readers never see a new
    # registry pointing at old or missing artifacts.
    staged: list[tuple[Path, Path]] = []
    try:
        for relative, data in downloaded:
            target = _target_path(settings.artifact_dir, relative)
            temporary = _write_temp(target, data)
            staged.append((temporary, target))
        registry_target = settings.artifact_dir.resolve() / "registry.json"
        registry_target.parent.mkdir(parents=True, exist_ok=True)
        registry_temporary = _write_temp(registry_target, registry_bytes)
        staged.append((registry_temporary, registry_target))
        for temporary, target in staged:
            os.replace(temporary, target)
    except Exception:
        for temporary, _target in staged:
            temporary.unlink(missing_ok=True)
        raise

    return {
        "status": "restored",
        "artifacts": len(downloaded),
        "registrySha256": hashlib.sha256(registry_bytes).hexdigest(),
    }


def restore_model_state() -> dict[str, object]:
    settings = get_settings()
    if not settings.backend_url:
        return {"status": "not-configured"}
    try:
        return _restore(settings)
    except Exception as error:  # noqa: BLE001 - startup must continue fail-closed
        message = str(error) or error.__class__.__name__
        return {"status": "failed", "error": _sanitize(message, settings)}

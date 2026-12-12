"""Pluggable artifact storage for checkpoints and trajectories (Local & GCS / fake-gcs-server)."""

from __future__ import annotations

import json
import os
import shutil
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class ArtifactStore(ABC):
    """Minimal key-based object storage interface shared by Cloud Batch, BYOC, and tests."""

    @abstractmethod
    def upload_file(self, local_path: Path, remote_key: str) -> None:
        ...

    @abstractmethod
    def download_file(self, remote_key: str, local_path: Path) -> None:
        ...

    @abstractmethod
    def exists(self, remote_key: str) -> bool:
        ...

    @abstractmethod
    def list_keys(self, prefix: str = "") -> list[str]:
        ...

    def upload_json(self, data: dict[str, Any], remote_key: str, tmp_dir: Path) -> None:
        tmp = tmp_dir / f".tmp_{Path(remote_key).name}"
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        try:
            self.upload_file(tmp, remote_key)
        finally:
            if tmp.exists():
                tmp.unlink()

    def download_json(self, remote_key: str, tmp_dir: Path) -> dict[str, Any]:
        tmp = tmp_dir / f".tmp_dl_{Path(remote_key).name}"
        try:
            self.download_file(remote_key, tmp)
            return json.loads(tmp.read_text(encoding="utf-8"))
        finally:
            if tmp.exists():
                tmp.unlink()


class LocalFileStore(ArtifactStore):
    """Filesystem-backed ArtifactStore for local BYOC runs and fast unit tests."""

    def __init__(self, root_dir: Path | str):
        self.root = Path(root_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, remote_key: str) -> Path:
        clean = remote_key.lstrip("/")
        target = (self.root / clean).resolve()
        if not str(target).startswith(str(self.root)):
            raise ValueError(f"Path traversal blocked for key: {remote_key!r}")
        return target

    def upload_file(self, local_path: Path, remote_key: str) -> None:
        dst = self._resolve(remote_key)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst.with_suffix(dst.suffix + ".uploading")
        shutil.copyfile(local_path, tmp_dst)
        os.replace(tmp_dst, dst)

    def download_file(self, remote_key: str, local_path: Path) -> None:
        src = self._resolve(remote_key)
        if not src.exists():
            raise FileNotFoundError(f"Key not found in LocalFileStore: {remote_key}")
        local_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, local_path)

    def exists(self, remote_key: str) -> bool:
        return self._resolve(remote_key).exists()

    def list_keys(self, prefix: str = "") -> list[str]:
        clean_prefix = prefix.lstrip("/")
        results: list[str] = []
        for p in sorted(self.root.rglob("*")):
            if p.is_file():
                rel = p.relative_to(self.root).as_posix()
                if rel.startswith(clean_prefix):
                    results.append(rel)
        return results


class HttpGCSStore(ArtifactStore):
    """GCS JSON API client compatible with fake-gcs-server and unauthenticated emulators.

    For production GCP workloads with IAM credentials, pass `use_sdk=True` via
    `build_artifact_store("gs://bucket/prefix")` which delegates to google-cloud-storage.
    """

    def __init__(self, bucket: str, prefix: str = "", endpoint_url: str | None = None):
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        base = endpoint_url or os.environ.get("STORAGE_EMULATOR_HOST", "http://127.0.0.1:4443")
        self.endpoint = base.rstrip("/")

    def _full_key(self, remote_key: str) -> str:
        clean = remote_key.lstrip("/")
        return f"{self.prefix}/{clean}" if self.prefix else clean

    def upload_file(self, local_path: Path, remote_key: str) -> None:
        obj_name = urllib.parse.quote(self._full_key(remote_key), safe="")
        url = f"{self.endpoint}/upload/storage/v1/b/{self.bucket}/o?uploadType=media&name={obj_name}"
        data = local_path.read_bytes()
        req = urllib.request.Request(
            url,
            data=data,
            method="POST",
            headers={"Content-Type": "application/octet-stream", "Content-Length": str(len(data))},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            if resp.status not in (200, 201):
                raise RuntimeError(f"GCS upload failed ({resp.status}) for {remote_key}")

    def download_file(self, remote_key: str, local_path: Path) -> None:
        obj_name = urllib.parse.quote(self._full_key(remote_key), safe="")
        url = f"{self.endpoint}/storage/v1/b/{self.bucket}/o/{obj_name}?alt=media"
        local_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                local_path.write_bytes(resp.read())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise FileNotFoundError(f"GCS object not found: gs://{self.bucket}/{self._full_key(remote_key)}") from e
            raise

    def exists(self, remote_key: str) -> bool:
        obj_name = urllib.parse.quote(self._full_key(remote_key), safe="")
        url = f"{self.endpoint}/storage/v1/b/{self.bucket}/o/{obj_name}"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status == 200
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            raise

    def list_keys(self, prefix: str = "") -> list[str]:
        full_prefix = self._full_key(prefix) if prefix else self.prefix
        q = urllib.parse.quote(full_prefix, safe="")
        url = f"{self.endpoint}/storage/v1/b/{self.bucket}/o?prefix={q}"
        with urllib.request.urlopen(url, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        items = payload.get("items", []) or []
        strip_head = f"{self.prefix}/" if self.prefix else ""
        keys: list[str] = []
        for item in items:
            name = item["name"]
            if strip_head and name.startswith(strip_head):
                name = name[len(strip_head) :]
            keys.append(name)
        return sorted(keys)


class GCSArtifactStore(ArtifactStore):
    """Production Google Cloud Storage backend using google-cloud-storage SDK."""

    def __init__(self, bucket: str, prefix: str = ""):
        from google.cloud import storage

        self.bucket_name = bucket
        self.prefix = prefix.strip("/")
        self._client = storage.Client()
        self._bucket = self._client.bucket(bucket)

    def _full_key(self, remote_key: str) -> str:
        clean = remote_key.lstrip("/")
        return f"{self.prefix}/{clean}" if self.prefix else clean

    def upload_file(self, local_path: Path, remote_key: str) -> None:
        blob = self._bucket.blob(self._full_key(remote_key))
        blob.upload_from_filename(str(local_path))

    def download_file(self, remote_key: str, local_path: Path) -> None:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        blob = self._bucket.blob(self._full_key(remote_key))
        blob.download_to_filename(str(local_path))

    def exists(self, remote_key: str) -> bool:
        return self._bucket.blob(self._full_key(remote_key)).exists()

    def list_keys(self, prefix: str = "") -> list[str]:
        full_prefix = self._full_key(prefix) if prefix else self.prefix
        strip_head = f"{self.prefix}/" if self.prefix else ""
        keys = []
        for blob in self._client.list_blobs(self.bucket_name, prefix=full_prefix):
            name = blob.name
            if strip_head and name.startswith(strip_head):
                name = name[len(strip_head) :]
            keys.append(name)
        return sorted(keys)


def build_artifact_store(uri: str, endpoint_url: str | None = None) -> ArtifactStore:
    """Create an ArtifactStore from a URI: 'file:///path', '/path', or 'gs://bucket/prefix'."""
    if uri.startswith("gs://"):
        without_scheme = uri[len("gs://") :]
        parts = without_scheme.split("/", 1)
        bucket = parts[0]
        prefix = parts[1] if len(parts) > 1 else ""
        emu = endpoint_url or os.environ.get("STORAGE_EMULATOR_HOST")
        if emu:
            return HttpGCSStore(bucket=bucket, prefix=prefix, endpoint_url=emu)
        return GCSArtifactStore(bucket=bucket, prefix=prefix)
    if uri.startswith("file://"):
        return LocalFileStore(uri[len("file://") :])
    return LocalFileStore(uri)

"""Small, bounded, versioned disk cache for expensive experiment artifacts.

The cache is intentionally opt-in through ``SAMPLING_ZOO_DISK_CACHE_DIR``.
Entries are written atomically, names are content-addressed, and incompatible
schema versions are ignored.  It is meant for trusted local artifacts only:
values use pickle so fitted sklearn objects and NumPy arrays can be restored.
"""

from __future__ import annotations

import hashlib
import os
import pickle
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd


_CACHE_FORMAT_VERSION = 1


def estimate_artifact_bytes(value: Any, _seen: set[int] | None = None) -> int:
    """Conservative estimate of large array/dataframe payloads in an object."""

    seen = set() if _seen is None else _seen
    identity = id(value)
    if identity in seen:
        return 0
    seen.add(identity)
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if isinstance(value, (pd.DataFrame, pd.Series)):
        usage = value.memory_usage(index=True, deep=True)
        return int(usage.sum() if hasattr(usage, "sum") else usage)
    if isinstance(value, dict):
        return sum(estimate_artifact_bytes(item, seen) for item in value.values())
    if isinstance(value, (list, tuple, set)):
        return sum(estimate_artifact_bytes(item, seen) for item in value)
    data = getattr(value, "data", None)
    indices = getattr(value, "indices", None)
    indptr = getattr(value, "indptr", None)
    if all(isinstance(item, np.ndarray) for item in (data, indices, indptr)):
        return int(data.nbytes + indices.nbytes + indptr.nbytes)
    attributes = getattr(value, "__dict__", None)
    if isinstance(attributes, dict):
        return estimate_artifact_bytes(attributes, seen)
    return 0


def configured_disk_cache(
    namespace: str,
    *,
    schema_version: str,
) -> Optional["VersionedDiskCache"]:
    root = os.getenv("SAMPLING_ZOO_DISK_CACHE_DIR", "").strip()
    if not root:
        return None
    return VersionedDiskCache(
        Path(root),
        namespace=namespace,
        schema_version=schema_version,
    )


class VersionedDiskCache:
    def __init__(
        self,
        root: Path,
        *,
        namespace: str,
        schema_version: str,
    ) -> None:
        safe_namespace = "".join(
            char if char.isalnum() or char in {"-", "_"} else "_"
            for char in str(namespace)
        )
        self.directory = Path(root).expanduser().resolve() / safe_namespace
        self.schema_version = str(schema_version)
        self.directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _key_digest(key: str) -> str:
        return hashlib.sha256(str(key).encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.directory / f"{self._key_digest(key)}.pkl"

    @property
    def max_entry_bytes(self) -> int:
        return self._max_entry_bytes()

    @staticmethod
    def _max_entry_bytes() -> int:
        raw = os.getenv("SAMPLING_ZOO_DISK_CACHE_MAX_ENTRY_MB", "1024")
        try:
            return max(0, int(float(raw) * 1024 * 1024))
        except ValueError:
            return 1024 * 1024 * 1024

    @staticmethod
    def _max_total_bytes() -> int:
        raw = os.getenv("SAMPLING_ZOO_DISK_CACHE_MAX_GB", "40")
        try:
            return max(0, int(float(raw) * 1024 * 1024 * 1024))
        except ValueError:
            return 40 * 1024 * 1024 * 1024

    def load(self, key: str) -> Any | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            if self._max_entry_bytes() and path.stat().st_size > self._max_entry_bytes():
                return None
            with path.open("rb") as handle:
                payload = pickle.load(handle)
            if not isinstance(payload, dict):
                return None
            if payload.get("format_version") != _CACHE_FORMAT_VERSION:
                return None
            if payload.get("schema_version") != self.schema_version:
                return None
            if payload.get("key_digest") != self._key_digest(key):
                return None
            os.utime(path, None)
            return payload.get("value")
        except (OSError, EOFError, pickle.PickleError, AttributeError, ImportError):
            return None

    def store(self, key: str, value: Any) -> bool:
        if self._max_entry_bytes() <= 0 or self._max_total_bytes() <= 0:
            return False
        path = self._path(key)
        temporary = path.with_name(
            f".{path.name}.{os.getpid()}.tmp"
        )
        payload = {
            "format_version": _CACHE_FORMAT_VERSION,
            "schema_version": self.schema_version,
            "key_digest": self._key_digest(key),
            "value": value,
        }
        try:
            with temporary.open("wb") as handle:
                pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
                handle.flush()
                os.fsync(handle.fileno())
            if temporary.stat().st_size > self._max_entry_bytes():
                temporary.unlink(missing_ok=True)
                return False
            os.replace(temporary, path)
            self._evict_to_limit()
            return True
        except (OSError, pickle.PickleError, AttributeError, TypeError):
            temporary.unlink(missing_ok=True)
            return False

    def _evict_to_limit(self) -> None:
        limit = self._max_total_bytes()
        entries = []
        total = 0
        try:
            for path in self.directory.glob("*.pkl"):
                stat = path.stat()
                total += stat.st_size
                entries.append((stat.st_mtime, stat.st_size, path))
        except OSError:
            return
        for _mtime, size, path in sorted(entries):
            if total <= limit:
                break
            try:
                path.unlink()
            except OSError:
                continue
            total -= size

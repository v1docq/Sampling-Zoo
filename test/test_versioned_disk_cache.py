from __future__ import annotations

import numpy as np

from sampling_zoo.core.utils.versioned_disk_cache import VersionedDiskCache


def test_versioned_disk_cache_roundtrip_and_schema_guard(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("SAMPLING_ZOO_DISK_CACHE_MAX_ENTRY_MB", "4")
    monkeypatch.setenv("SAMPLING_ZOO_DISK_CACHE_MAX_GB", "1")
    cache = VersionedDiskCache(
        tmp_path,
        namespace="predictions",
        schema_version="v1",
    )
    value = {"chunk_0": np.arange(20, dtype=float)}

    assert cache.store("same-key", value) is True
    restored = cache.load("same-key")
    np.testing.assert_array_equal(restored["chunk_0"], value["chunk_0"])

    incompatible = VersionedDiskCache(
        tmp_path,
        namespace="predictions",
        schema_version="v2",
    )
    assert incompatible.load("same-key") is None


def test_versioned_disk_cache_rejects_oversized_entry(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("SAMPLING_ZOO_DISK_CACHE_MAX_ENTRY_MB", "0.001")
    monkeypatch.setenv("SAMPLING_ZOO_DISK_CACHE_MAX_GB", "1")
    cache = VersionedDiskCache(
        tmp_path,
        namespace="structures",
        schema_version="v1",
    )

    assert cache.store("large", np.zeros(10_000, dtype=float)) is False
    assert cache.load("large") is None

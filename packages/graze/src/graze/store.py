"""Storage facade re-exporting GrazeStore and pluggable storage backends."""

from __future__ import annotations

from graze.storage import (
    FallbackStorageBackend,
    MigrationSummary,
    PostgresStorageBackend,
    ProjectionSpec,
    ReplaySummary,
    SqliteStorageBackend,
    StorageBackend,
    StorageError,
    StorageStatus,
    StorageUnavailableError,
    migrate_storage,
    open_storage_backend,
)

GrazeStore = SqliteStorageBackend

__all__ = [
    "FallbackStorageBackend",
    "GrazeStore",
    "MigrationSummary",
    "PostgresStorageBackend",
    "ProjectionSpec",
    "ReplaySummary",
    "SqliteStorageBackend",
    "StorageBackend",
    "StorageError",
    "StorageStatus",
    "StorageUnavailableError",
    "migrate_storage",
    "open_storage_backend",
]

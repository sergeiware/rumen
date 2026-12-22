"""Pluggable storage backends for graze."""

from graze.storage.base import (
    MigrationSummary,
    ReplaySummary,
    StorageBackend,
    StorageError,
    StorageStatus,
    StorageUnavailableError,
    resolve_projection_value,
    validate_sql_identifier,
)
from graze.storage.fallback import FallbackStorageBackend, migrate_storage, open_storage_backend
from graze.storage.postgres import PostgresStorageBackend, ProjectionSpec
from graze.storage.sqlite import SqliteStorageBackend

__all__ = [
    "FallbackStorageBackend",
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
    "resolve_projection_value",
    "validate_sql_identifier",
]

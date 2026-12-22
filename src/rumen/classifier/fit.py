"""Fit and load the per-facet HMC classifier bundle used by the live cascade."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from sqlalchemy.orm import Session

from rumen.embeddings import EmbeddingProvider
from rumen.storage import SqlAlchemyCurationStore
from rumen.taxonomy.hmc.fit import (
    FacetFitReport,
    fit_all_facets_from_store,
    load_report_bundle,
    save_report_bundle,
)

if TYPE_CHECKING:
    from rumen.storage import CurationStore


def fit_from_session(
    session: Session,
    *,
    provider: EmbeddingProvider | None = None,
    path_consistency_floor: float = 0.75,
    facets: list[str] | None = None,
    seed_existing: bool = False,
    provisional_gold_path: str | Path | None = None,
    teacher_file: str | Path | None = None,
    model: str = "centroid",
) -> dict[str, FacetFitReport]:
    return fit_from_store(
        SqlAlchemyCurationStore(session),
        provider=provider,
        path_consistency_floor=path_consistency_floor,
        facets=facets,
        seed_existing=seed_existing,
        provisional_gold_path=provisional_gold_path,
        teacher_file=teacher_file,
        model=model,
    )


def fit_from_store(
    store: CurationStore,
    *,
    provider: EmbeddingProvider | None = None,
    path_consistency_floor: float = 0.75,
    facets: list[str] | None = None,
    seed_existing: bool = False,
    provisional_gold_path: str | Path | None = None,
    teacher_file: str | Path | None = None,
    model: str = "centroid",
) -> dict[str, FacetFitReport]:
    """Fit bootstrap-present facets; flat feed-item categories are intentionally ignored."""
    reports = fit_all_facets_from_store(
        store,
        facets=facets,
        provider=provider,
        path_consistency_floor=path_consistency_floor,
        seed_existing=seed_existing,
        provisional_gold_path=provisional_gold_path,
        teacher_file=teacher_file,
        model=model,
    )
    if not reports:
        raise ValueError("no bootstrap-present facets to fit")
    return reports


def save_classifier(reports: dict[str, FacetFitReport], path: str | Path) -> None:
    """Compatibility-named configuration seam; persists an HMC directory bundle."""
    save_report_bundle(reports, path)


def load_classifier(
    path: str | Path, provider: EmbeddingProvider | None = None
) -> dict[str, FacetFitReport] | None:
    """Load the HMC report bundle; no flat artifact fallback exists."""
    return load_report_bundle(path, provider=provider)

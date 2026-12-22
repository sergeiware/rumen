"""Curation storage port and backend selection for runtime entry points.

The SQLAlchemy engine remains the only implemented backend. Unsupported backend
selections fail before a database connection is opened.
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict, deque
from collections.abc import Iterable, Iterator, Sequence
from collections.abc import Set as AbstractSet
from contextlib import AbstractContextManager, ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from itertools import islice
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NotRequired,
    Protocol,
    TypedDict,
    Unpack,
    runtime_checkable,
)
from urllib.parse import quote, urljoin, urlsplit

import numpy as np

try:
    import fcntl
except ImportError:
    fcntl = None

from sqlalchemy import and_, delete, func, or_, select, text, update
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlalchemy.orm.exc import ObjectDeletedError
from sqlalchemy.sql.elements import ColumnElement

from rumen.adapters import is_x_derived
from rumen.adapters.base import RawItem, SourceChange
from rumen.classifier import cascade, metrics
from rumen.classifier.cascade import (
    ClassificationConcept,
    ClassificationError,
    ClassificationItem,
    ClassificationOperations,
    ClassificationResult,
    FacetAssignment,
    FacetDecision,
)
from rumen.classifier.metrics import _snapshots_in_range
from rumen.config import PipelineConfig
from rumen.db.engine import batched_write_mode, get_engine
from rumen.digest_delivery import DigestAlreadySent, DigestEditionStore, RenderedDigest
from rumen.dropped_items import log_drop
from rumen.embeddings import EMBEDDING_DIM, cosine_similarity, decode_embedding, encode_embedding
from rumen.grouping._sqlalchemy import SqlAlchemyGroupingOperations
from rumen.grouping.canonicalize import canonicalize_url
from rumen.grouping.merge import _record_non_duplicate, _unmerge_item, requeue_source_refresh
from rumen.grouping.operations import GroupingOperations
from rumen.keyword_filter import KeywordFilterOperations, bypasses_inclusion, evaluate_keyword_rules
from rumen.models import (
    BacklogCandidate,
    BacklogCandidateDisposition,
    BacklogCandidatePromotion,
    BacklogCandidateTaskLink,
    BacklogMappingReview,
    BacklogMiningRun,
    BacklogTaskMatch,
    ClassificationCorrection,
    ClassifierMetricSnapshot,
    Digest,
    DigestEdition,
    DigestEntity,
    DroppedItem,
    FeedFeedback,
    FeedItem,
    FeedKeyword,
    FeedRun,
    FeedView,
    GraphObservation,
    InterestProfileRow,
    ItemConcept,
    SkosConcept,
    SkosRelation,
    SourceMaintenanceRun,
    TaxonomyRevision,
    TopicEntity,
    YouTubeVideoState,
    topic_entity_not_fully_source_deleted,
)
from rumen.ranking.interest_profile import InterestProfile
from rumen.ranking.rank import RankedEntity, RankingOperations, RankInput
from rumen.source_maintenance import MaintenanceOperations
from rumen.views import UnknownViewError, _filtered_items_statement, stale_facet_concept_ids
from rumen.x_dedup import x_derived_source_clause

if TYPE_CHECKING:
    from rumen.backlog_mining.review import CandidateReview, CandidateSummary, RenderedCandidate
    from rumen.backlog_mining.task_store import TaskInventory, TaskInventoryItem
    from rumen.taxonomy.audit.detect import AuditInventory
    from rumen.taxonomy.audit.propose import AuditProposal
    from rumen.taxonomy.donors.graft import MappingMetadata
    from rumen.taxonomy.hmc.fit import BootstrapExample
    from rumen.taxonomy.hmc.gold_eval import GoldExample
    from rumen.taxonomy.materialize import (
        MaterializationResult,
        TaxonomyConceptRow,
        TaxonomyRelationRow,
    )
    from rumen.youtube_enrichment import TranscriptTrack


@dataclass(slots=True)
class IngestRun:
    id: int
    source: str
    started_at: datetime
    completed_at: datetime | None = None
    high_water_mark: str | None = None
    items_fetched: int = 0
    items_passed_filter: int = 0
    status: str = "running"
    error_message: str | None = None
    source_state: dict | None = None
    diagnostics: dict | None = None


@dataclass(frozen=True, slots=True)
class AppendBatch:
    next_offset: int
    inserted: int
    cursor: datetime | None


class IngestOperations(Protocol):
    """Ingest operations sharing the existing run and batch commit boundaries."""

    def last_completed_context(self, source: str) -> tuple[datetime | None, dict | None]: ...

    def start_ingest_run(self, source: str, started_at: datetime) -> IngestRun: ...

    def append_ingest_batch(
        self,
        source: str,
        items: Sequence[RawItem],
        *,
        offset: int,
        cursor: datetime | None,
        batch_size: int,
    ) -> AppendBatch:
        """Commit a full batch of new rows. Finish the short tail with the run outcome."""
        ...

    def apply_source_changes(
        self,
        source: str,
        changes: Sequence[SourceChange],
        *,
        offset: int,
        applied: int,
        batch_size: int,
    ) -> tuple[int, int]: ...

    def finish_ingest_run(self, run: IngestRun, *, write_diagnostics: bool = False) -> None: ...


class ClassificationReviewInput(TypedDict):
    item_table: str
    item_id: int
    facet: str
    corrected_concept_ids: Iterable[int]
    actor: str
    rationale: str
    source: str
    classifier_context: NotRequired[dict | None]
    out_of_scope: NotRequired[frozenset[str]]
    route: NotRequired[str | None]


class ClassificationReviewReceipt(TypedDict):
    id: int
    item_table: str
    item_id: int
    facet: str
    action: str
    status: str


class TaxonomyRollbackReceipt(TypedDict):
    revision_id: int
    reverts: int | None


@dataclass(frozen=True, slots=True)
class FeedItemRow:
    id: int
    source: str
    title: str
    url: str
    category: str | None
    published_at: datetime
    matched_keywords: list[str] | None
    topic_entity_id: int | None


ItemFeedback = dict[int, tuple[float | None, int | None]]


@dataclass(frozen=True, slots=True)
class FeedItemPage:
    items: list[FeedItemRow]
    feedback: ItemFeedback


@dataclass(frozen=True, slots=True)
class SavedView:
    id: int
    name: str
    is_default: int


@dataclass(frozen=True, slots=True)
class ManagedKeyword:
    id: int
    keyword: str
    keyword_type: str


class FeedStatusRun(TypedDict):
    source: str
    status: str
    high_water_mark: str | None
    error_message: str | None


class FeedStatusMaintenance(TypedDict):
    source: str
    status: str
    items_checked: int
    items_purged: int


class StaleView(TypedDict):
    name: str
    concept_ids: list[int]


class FeedStatus(TypedDict):
    runs: list[FeedStatusRun]
    maintenance: list[FeedStatusMaintenance]
    stale_views: list[StaleView]


@dataclass(frozen=True, slots=True)
class SourceHealthState:
    source: str
    last_ok: datetime | None
    last_status: str | None


@dataclass(frozen=True, slots=True)
class FeedHealthSnapshot:
    sources: list[SourceHealthState]
    digest_generated_at: datetime | None


class FeedItemNotFoundError(LookupError):
    pass


class RatingReceipt(TypedDict):
    topic_entity_id: int
    rating: int


@dataclass(frozen=True, slots=True)
class VectorRecallHit:
    entity_id: int
    score: float


@dataclass(frozen=True, slots=True)
class DigestSource:
    source: str
    url: str
    title: str | None
    content: str | None


@dataclass(frozen=True, slots=True)
class DigestTopic:
    id: int
    canonical_title: str
    canonical_url: str
    display_title: str | None
    category: str | None
    source_count: int
    embedding: bytes | None
    updated_at: datetime
    sources: list[DigestSource]
    topic_label: str | None


@dataclass(frozen=True, slots=True)
class StoredDigest:
    id: int
    period_start: datetime
    period_end: datetime
    content_json: dict
    content_markdown: str
    model_used: str | None


@dataclass(frozen=True, slots=True)
class StoredDigestEdition:
    idempotency_key: str
    digest: RenderedDigest
    status: str


@dataclass(frozen=True, slots=True)
class MiningTopic:
    id: int
    canonical_title: str
    canonical_url: str
    stable_id_kind: str | None
    stable_id_value: str | None
    category: str | None
    rank_position: int | None
    relevance_score: float | None
    is_exploration: int | None
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class MiningSource:
    id: int
    url: str
    content: str | None
    published_at: datetime


class MiningDigest(TypedDict):
    id: int
    excerpt: str


class MiningCandidateInput(TypedDict):
    fingerprint: str
    topic_entity_id: int
    target_identity: str
    digest_id: int | None
    source_snapshot: dict[str, Any]
    content_snapshot: dict[str, Any]
    assessment: dict[str, Any]
    configuration_snapshot: dict[str, Any]
    evidence: list[dict[str, Any]]


class MappingReviewInput(TypedDict):
    mining_run_id: int
    topic_entity_id: int
    category: str | None
    status: str
    confidence: float
    threshold: float
    target_identity: str | None
    decision_inputs: dict[str, Any]


@dataclass(frozen=True, slots=True)
class MiningCandidate:
    id: int
    content_snapshot: dict[str, Any]


MiningFamilyDisposition = Literal[
    "closed_review", "linked", "missing_from_complete_inventory", "open_unlinked"
]


@dataclass(frozen=True, slots=True)
class BacklogReviewTarget:
    id: int
    fingerprint: str
    state: str
    task_store: str | None
    task_store_path: str | None
    release_priority: int | None = None


@dataclass(frozen=True, slots=True)
class BacklogDispositionReceipt:
    frame_id: str
    action: str
    candidate_id: int | None


class BacklogDispositionInput(TypedDict):
    action: str
    actor: str
    rationale: str
    payload: NotRequired[dict[str, Any] | None]
    review_id: NotRequired[str | None]
    expected_head: NotRequired[str | None]
    replacement_candidate_id: NotRequired[int | None]
    merge_target_candidate_id: NotRequired[int | None]


class PromotionResult(TypedDict):
    operation_id: str
    state: str
    resumed: NotRequired[bool]


class PromotionStepReceipt(TypedDict):
    step: str
    task: str
    adopted: NotRequired[bool]
    parent: NotRequired[str]


@dataclass(frozen=True, slots=True)
class PromotionProgress:
    state: str
    step_receipts: list[PromotionStepReceipt]
    correlation_markers: dict[str, str]


class PromotionTaskIdentity(TypedDict):
    task_store: str
    external_task_key: str


@dataclass(frozen=True, slots=True)
class ObservedPromotionLink:
    task_store: str
    external_task_key: str
    closure_class: str


class BacklogMiningOperations(Protocol):
    def start_run(self, config_snapshot: dict[str, Any]) -> int: ...

    def complete_run(self, run_id: int, counts: dict[str, int], completed_at: datetime) -> None: ...

    def fail_run(
        self, run_id: int, counts: dict[str, int], error: dict[str, str], completed_at: datetime
    ) -> None: ...

    def ranked_topic_ids(self) -> list[int]: ...

    def topic(self, entity_id: int) -> MiningTopic: ...

    def sources(self, entity_id: int) -> list[MiningSource]: ...

    def current_digest(
        self, entity_id: int, *, period_start: datetime, period_end: datetime
    ) -> MiningDigest | None: ...

    def trusted_category(self, entity_id: int, category: str | None) -> bool: ...

    def routing_history(self, revision: str) -> tuple[set[str | None], dict[int, set[str]]]: ...

    def stage_mapping_review(self, **review: Unpack[MappingReviewInput]) -> None: ...

    def publish_mapping_review(self, notification: tuple[str, str | None] | None) -> None: ...

    def observe_candidate_family(
        self,
        entity_id: int,
        target_identity: str,
        inventory: TaskInventory,
        run_id: int,
        evidence: list[dict[str, Any]],
        *,
        check_incomplete: bool,
    ) -> tuple[MiningFamilyDisposition | None, bool]: ...

    def record_discovered_match(
        self,
        run_id: int,
        item: TaskInventoryItem,
        checked_at: datetime | None,
        *,
        is_closed: bool,
        **draft: Unpack[MiningCandidateInput],
    ) -> None: ...

    def create_draft(
        self, **draft: Unpack[MiningCandidateInput]
    ) -> tuple[MiningCandidate, bool]: ...

    def resume_automatic_promotions(self) -> None: ...

    def promote_automatic(self, candidate_id: int) -> None: ...

    def has_candidate_evidence_links(self, candidate_id: int) -> bool: ...

    def record_incomplete_draft(self, candidate_id: int, missing: list[str]) -> None: ...


@runtime_checkable
class CurationStore(DigestEditionStore, Protocol):
    """Storage interface for curation entry points."""

    def ingestion(self) -> AbstractContextManager[IngestOperations]:
        """Scope ingestion operations to the store's write session."""
        ...

    def maintenance(self) -> AbstractContextManager[MaintenanceOperations]:
        """Scope source maintenance operations to the store's write session."""
        ...

    def materialize_taxonomy(
        self,
        concepts: list[TaxonomyConceptRow],
        relations: list[TaxonomyRelationRow],
        *,
        mappings: Sequence[tuple[int, int, MappingMetadata]] = (),
    ) -> MaterializationResult: ...

    def write_bootstrap_label(
        self,
        item_table: str,
        item_id: int,
        *,
        concept_id: int,
        facet: str,
        confidence: float,
        method: str,
    ) -> int | None: ...

    def training_facets(self, *, seed_existing: bool) -> list[str]: ...

    def training_bootstrap_examples(
        self, facet: str, *, seed_existing: bool, exclude_items: AbstractSet[tuple[str, int]]
    ) -> list[BootstrapExample]: ...

    def training_human_gold(self, facet: str) -> list[GoldExample]: ...

    def training_item_texts(
        self, keys: Sequence[tuple[str, int]]
    ) -> dict[tuple[str, int], str]: ...

    def training_facet_parents(self, facet: str) -> dict[int, set[int]]: ...

    def adjudication_seed_groups(
        self, facet: str, *, exclude_items: frozenset[tuple[str, int]]
    ) -> dict[int, list[int]]: ...

    def offline_feed_items(self, ids: Sequence[int]) -> list[ClassificationItem | None]: ...

    def offline_facet_concepts(
        self, facet: str, *, ordered: bool = False
    ) -> list[ClassificationConcept]: ...

    def taxonomy_audit_inventory(self) -> AuditInventory: ...

    def taxonomy_concepts_for_clustering(self) -> list[ClassificationConcept]: ...

    def apply_taxonomy_proposal(
        self, proposal: AuditProposal, *, audit_run_id: str, actor: str = "system:taxonomy-audit"
    ) -> int: ...

    def rollback_taxonomy_revision(
        self, revision_id: int, *, audit_run_id: str, actor: str = "system:taxonomy-audit"
    ) -> TaxonomyRollbackReceipt: ...

    def record_classification_review(
        self, **review: Unpack[ClassificationReviewInput]
    ) -> ClassificationReviewReceipt: ...

    def classification(self) -> AbstractContextManager[ClassificationOperations]: ...

    def classifier_snapshots(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        threshold: float | None = None,
    ) -> list[dict]: ...

    def keyword_filter(self) -> AbstractContextManager[KeywordFilterOperations]: ...

    def grouping(self) -> AbstractContextManager[GroupingOperations]: ...

    def ranking(self) -> AbstractContextManager[RankingOperations]: ...

    def find_digest(self, period_start: datetime, period_end: datetime) -> StoredDigest | None: ...

    def find_digest_edition(
        self, period_start: datetime, period_end: datetime
    ) -> StoredDigestEdition | None: ...

    def create_digest_edition(
        self,
        period_start: datetime,
        period_end: datetime,
        digest: RenderedDigest,
        *,
        content_sha256: str,
        idempotency_key: str,
    ) -> StoredDigestEdition: ...

    def digest_inputs(
        self, period_start: datetime, period_end: datetime, limit: int
    ) -> tuple[list[int], int]: ...

    def digest_topics(
        self, ids: Sequence[int], *, include_topic_labels: bool = False
    ) -> list[DigestTopic]: ...

    def save_digest(
        self,
        *,
        period_start: datetime,
        period_end: datetime,
        sections: dict,
        markdown: str,
        model_used: str,
        ranked_ids: Sequence[int],
        display_titles: dict[int, str],
    ) -> StoredDigest: ...

    def save_digest_polish(
        self, digest_id: int, *, sections: dict, markdown: str, model_used: str
    ) -> StoredDigest: ...

    def digest_candidate_fingerprints(self, digest_id: int) -> list[str]: ...

    def backlog_mining(self) -> AbstractContextManager[BacklogMiningOperations]: ...

    def record_mining_alert(self, run_id: int | None, payload: dict[str, str | None]) -> None: ...

    def list_backlog_candidates(
        self, *, state: str | None = None, include_drafts: bool = False
    ) -> list[CandidateSummary]: ...

    def backlog_candidate_review(
        self, identifier: str, *, lock_id: int | None = None
    ) -> CandidateReview: ...

    def backlog_review(
        self, *, write: bool = False, commit_on_promotion_error: bool = False
    ) -> AbstractContextManager[CurationStore]: ...

    def backlog_review_target(self, identifier: str) -> BacklogReviewTarget: ...

    def render_backlog_candidate(
        self, candidate_id: int, *, allow_draft: bool = False, review_task: bool = False
    ) -> RenderedCandidate: ...

    def record_backlog_disposition(
        self, identifier: str, **disposition: Unpack[BacklogDispositionInput]
    ) -> BacklogDispositionReceipt: ...

    def undo_backlog_disposition(
        self, fingerprint: str, *, actor: str, rationale: str
    ) -> BacklogDispositionReceipt: ...

    def redo_backlog_disposition(
        self, fingerprint: str, *, actor: str, rationale: str
    ) -> BacklogDispositionReceipt: ...

    def automatic_promotion_lock(
        self, operation_id: str, store_path: str, *, local_only: bool = False
    ) -> AbstractContextManager[None]: ...

    def observe_promotion_link(
        self, candidate_id: int, observed: TaskInventoryItem
    ) -> ObservedPromotionLink: ...

    def record_promotion_link(
        self, candidate_id: int, task_store: str, task_id: str, role: str, operation_id: str
    ) -> PromotionTaskIdentity: ...

    def claim_promotion(
        self,
        operation_id: str,
        *,
        candidate_id: int,
        actor: str,
        primitives: list[str],
        requested_payload: dict[str, Any],
    ) -> PromotionProgress: ...

    def checkpoint_promotion(
        self,
        operation_id: str,
        *,
        step_receipts: list[PromotionStepReceipt],
        correlation_markers: dict[str, str],
    ) -> None: ...

    def complete_promotion(
        self,
        operation_id: str,
        *,
        selected_task_links: list[PromotionTaskIdentity],
        step_receipts: list[PromotionStepReceipt],
        before_observation: dict[str, Any] | None,
        after_observation: dict[str, Any] | None,
        correlation_markers: dict[str, str],
    ) -> PromotionResult: ...

    def fail_promotion(self, operation_id: str, *, error: str) -> None: ...

    def save_digest_markdown(self, digest_id: int, markdown: str | None) -> None: ...

    def title_candidates(self, threshold: float, limit: int) -> tuple[int, list[int]]: ...

    def title_candidate(self, entity_id: int, threshold: float) -> DigestTopic | None: ...

    def save_generated_title(
        self, entity_id: int, updated_at: datetime, threshold: float, title: str
    ) -> bool: ...

    def load_or_seed_profile(self) -> InterestProfile: ...

    def feed_surface(self, *, write: bool = False) -> AbstractContextManager[CurationStore]: ...

    def feed_items(
        self,
        *,
        view_name: str | None = None,
        category: str | None = None,
        source: str | None = None,
        since: datetime | None = None,
        limit: int | None = None,
        query: str | None = None,
        sort_by: str | None = None,
        include_feedback: bool = False,
    ) -> FeedItemPage: ...

    def latest_digest(self) -> StoredDigest | None: ...

    def related_items(
        self,
        item_id: int,
        *,
        hops: int = 3,
        expansion: int = 10,
        limit: int = 10,
        relationship: str | None = None,
    ) -> dict | None: ...

    def feed_status(self) -> FeedStatus: ...

    def feed_health_snapshot(self, window_start: datetime) -> FeedHealthSnapshot: ...

    def list_views(self) -> list[SavedView]: ...

    def create_view(self, name: str, *, category: str = "", source: str = "") -> SavedView: ...

    def rename_view(self, view_id: int, name: str) -> SavedView: ...

    def delete_view(self, view_id: int) -> None: ...

    def list_keywords(self) -> list[ManagedKeyword]: ...

    def save_keyword(
        self, keyword: str, keyword_type: str, *, keyword_id: int | None = None
    ) -> ManagedKeyword: ...

    def remove_keyword(self, keyword_id: int) -> None: ...

    def rate_feed_item(self, item_id: int, rating: int) -> tuple[FeedItemRow, ItemFeedback]: ...

    def rate_feed_entity(self, entity_id: int, rating: int) -> RatingReceipt: ...

    def recall_vector(
        self,
        query: Sequence[float] | np.ndarray,
        *,
        limit: int,
        eligible_ids: Sequence[int] | None = None,
    ) -> list[VectorRecallHit]: ...

    def recall_text(
        self,
        query: str,
        *,
        limit: int,
        category: str | None = None,
        source: str | None = None,
        since: datetime | None = None,
    ) -> list[int]: ...

    def split_group_item(self, item_id: int) -> int:
        """Split a stored pointer and return the new entity ID."""
        ...

    def reject_group_pair(self, entity_a_id: int, entity_b_id: int, *, resolved_by: str) -> None:
        """Record a human veto against automatically absorbing either entity into the other."""
        ...


class SqlAlchemyCurationStore:
    def __init__(self, engine: Engine | Session, *, retain_ingest_runs: bool = False) -> None:
        self._bind = engine
        self._run: FeedRun | None = None
        self._retained_ingest_runs: dict[int, FeedRun] | None = {} if retain_ingest_runs else None
        self._maintenance_run: SourceMaintenanceRun | None = None

    @property
    def engine(self) -> Engine:
        if isinstance(self._bind, Session):
            return self._bind.get_bind().engine
        return self._bind

    @contextmanager
    def session(self) -> Iterator[Session]:
        with Session(self.engine) as session, session.begin():
            yield session

    @contextmanager
    def ingestion(self) -> Iterator[IngestOperations]:
        if isinstance(self._bind, Session):
            yield self
            return
        with Session(self.engine) as owned_session:
            yield SqlAlchemyCurationStore(owned_session)

    @contextmanager
    def maintenance(self) -> Iterator[MaintenanceOperations]:
        if isinstance(self._bind, Session):
            yield self
            return
        with Session(self.engine) as owned_session:
            yield SqlAlchemyCurationStore(owned_session)

    @contextmanager
    def _operation_session(self) -> Iterator[Session]:
        if isinstance(self._bind, Session):
            yield self._bind
        else:
            with Session(self._bind) as session:
                yield session

    @contextmanager
    def _commit_operation(self, session: Session) -> Iterator[None]:
        try:
            yield
            session.commit()
        except Exception:
            session.rollback()
            raise

    def materialize_taxonomy(
        self,
        concepts: list[TaxonomyConceptRow],
        relations: list[TaxonomyRelationRow],
        *,
        mappings: Sequence[tuple[int, int, MappingMetadata]] = (),
    ) -> MaterializationResult:
        from rumen.taxonomy.donors.graft import _record_mapping
        from rumen.taxonomy.materialize import _materialize_rows

        with self._operation_session() as session:
            result = _materialize_rows(session, concepts, relations)
            for source_id, target_id, metadata in mappings:
                _record_mapping(session, source_id, target_id, metadata)
            if not isinstance(self._bind, Session):
                session.commit()
            return result

    def legacy_write_bootstrap_label(
        self,
        item_table: str,
        item_id: int,
        *,
        concept_id: int,
        facet: str,
        confidence: float,
        method: str,
    ) -> ItemConcept | None:
        from rumen.taxonomy.bootstrap.llm_teacher import _write_bootstrap_label

        return _write_bootstrap_label(
            self._session,
            item_table,
            item_id,
            concept_id=concept_id,
            facet=facet,
            confidence=confidence,
            method=method,
        )

    def write_bootstrap_label(
        self,
        item_table: str,
        item_id: int,
        *,
        concept_id: int,
        facet: str,
        confidence: float,
        method: str,
    ) -> int | None:
        with self._operation_session() as session:
            label = SqlAlchemyCurationStore(session).legacy_write_bootstrap_label(
                item_table,
                item_id,
                concept_id=concept_id,
                facet=facet,
                confidence=confidence,
                method=method,
            )
            label_id = label.id if label is not None else None
            if not isinstance(self._bind, Session):
                session.commit()
            return label_id

    def training_facets(self, *, seed_existing: bool) -> list[str]:
        with self._operation_session() as session:
            return list(
                session.scalars(
                    select(ItemConcept.facet).where(_training_methods(seed_existing)).distinct()
                ).all()
            )

    def training_bootstrap_examples(
        self, facet: str, *, seed_existing: bool, exclude_items: AbstractSet[tuple[str, int]]
    ) -> list[BootstrapExample]:
        from rumen.taxonomy.hmc.fit import BootstrapExample

        with self._operation_session() as session:
            labels = session.scalars(
                select(ItemConcept).where(
                    ItemConcept.facet == facet, _training_methods(seed_existing)
                )
            ).all()
            examples = []
            for label in labels:
                key = (label.item_table, label.item_id)
                if key not in exclude_items and (text := _training_item_text(session, *key)):
                    examples.append(
                        BootstrapExample(
                            f"{key[0]}:{key[1]}:{label.concept_id}",
                            text,
                            label.concept_id,
                            label.confidence,
                        )
                    )
            return examples

    def training_human_gold(self, facet: str) -> list[GoldExample]:
        from rumen.taxonomy.hmc.gold_eval import HUMAN_GOLD_METHOD_PREFIX, GoldExample

        with self._operation_session() as session:
            labels = session.scalars(
                select(ItemConcept).where(
                    ItemConcept.facet == facet,
                    ItemConcept.method.startswith(HUMAN_GOLD_METHOD_PREFIX),
                )
            ).all()
            grouped: dict[tuple[str, int], set[int]] = defaultdict(set)
            for label in labels:
                grouped[(label.item_table, label.item_id)].add(label.concept_id)
            return [
                GoldExample(text, frozenset(concept_ids), key)
                for key, concept_ids in grouped.items()
                if (text := _training_item_text(session, *key))
            ]

    def training_item_texts(self, keys: Sequence[tuple[str, int]]) -> dict[tuple[str, int], str]:
        with self._operation_session() as session:
            return {key: text for key in keys if (text := _training_item_text(session, *key))}

    def training_facet_parents(self, facet: str) -> dict[int, set[int]]:
        with self._operation_session() as session:
            concept_ids = set(
                session.scalars(select(SkosConcept.id).where(SkosConcept.facet == facet)).all()
            )
            parents: dict[int, set[int]] = {}
            if not concept_ids:
                return parents
            relations = session.scalars(
                select(SkosRelation).where(SkosRelation.relation_type.in_(("broader", "narrower")))
            ).all()
            for relation in relations:
                if {relation.source_concept_id, relation.target_concept_id} - concept_ids:
                    continue
                child, parent = (
                    (relation.source_concept_id, relation.target_concept_id)
                    if relation.relation_type == "broader"
                    else (relation.target_concept_id, relation.source_concept_id)
                )
                parents.setdefault(child, set()).add(parent)
            return parents

    def adjudication_seed_groups(
        self, facet: str, *, exclude_items: frozenset[tuple[str, int]]
    ) -> dict[int, list[int]]:
        from rumen.taxonomy.hmc.fit import SEED_METHODS
        from rumen.taxonomy.hmc.gold_eval import HUMAN_GOLD_METHOD_PREFIX

        with self._operation_session() as session:
            human_items = {
                (row.item_table, row.item_id)
                for row in session.scalars(
                    select(ItemConcept).where(
                        ItemConcept.facet == facet,
                        ItemConcept.method.startswith(HUMAN_GOLD_METHOD_PREFIX),
                    )
                )
            }
            by_concept: dict[int, list[int]] = defaultdict(list)
            for row in session.scalars(
                select(ItemConcept).where(
                    ItemConcept.facet == facet,
                    ItemConcept.item_table == "feed_items",
                    ItemConcept.method.in_(tuple(SEED_METHODS)),
                )
            ):
                if (row.item_table, row.item_id) not in human_items | exclude_items:
                    by_concept[row.concept_id].append(row.item_id)
            return dict(by_concept)

    def offline_feed_items(self, ids: Sequence[int]) -> list[ClassificationItem | None]:
        with self._operation_session() as session:
            return [
                project_item(row) if (row := session.get(FeedItem, item_id)) is not None else None
                for item_id in ids
            ]

    def offline_facet_concepts(
        self, facet: str, *, ordered: bool = False
    ) -> list[ClassificationConcept]:
        statement = select(SkosConcept).where(
            SkosConcept.facet == facet, SkosConcept.status == "active"
        )
        if ordered:
            statement = statement.order_by(SkosConcept.id)
        with self._operation_session() as session:
            return [
                ClassificationConcept(row.id, row.facet, row.pref_label, row.status)
                for row in session.scalars(statement)
            ]

    def taxonomy_audit_inventory(self) -> AuditInventory:
        from rumen.taxonomy.audit.detect import AuditInventory

        with self._operation_session() as session:
            concepts = [
                ClassificationConcept(row.id, row.facet, row.pref_label, row.status)
                for row in session.scalars(
                    select(SkosConcept)
                    .where(SkosConcept.status == "active")
                    .order_by(SkosConcept.id)
                )
            ]
            counts = dict(
                session.execute(
                    select(ItemConcept.concept_id, func.count(ItemConcept.id)).group_by(
                        ItemConcept.concept_id
                    )
                ).all()
            )
            relations = [
                (row.relation_type, row.source_concept_id, row.target_concept_id)
                for row in session.scalars(select(SkosRelation)).all()
            ]
            return AuditInventory(concepts, counts, relations)

    def taxonomy_concepts_for_clustering(self) -> list[ClassificationConcept]:
        with self._operation_session() as session:
            return [
                ClassificationConcept(row.id, row.facet, row.pref_label, row.status)
                for row in session.scalars(
                    select(SkosConcept)
                    .where(SkosConcept.status == "active")
                    .order_by(SkosConcept.facet, SkosConcept.id)
                )
            ]

    def legacy_apply_proposal(
        self, proposal: AuditProposal, *, audit_run_id: str, actor: str
    ) -> TaxonomyRevision:
        from rumen.taxonomy.audit.apply import _apply_proposal

        return _apply_proposal(self._session, proposal, audit_run_id=audit_run_id, actor=actor)

    def apply_taxonomy_proposal(
        self, proposal: AuditProposal, *, audit_run_id: str, actor: str = "system:taxonomy-audit"
    ) -> int:
        with self._operation_session() as session:
            with self._commit_operation(session):
                row = SqlAlchemyCurationStore(session).legacy_apply_proposal(
                    proposal, audit_run_id=audit_run_id, actor=actor
                )
            return row.id

    def legacy_rollback_revision(
        self, revision_id: int, *, audit_run_id: str, actor: str
    ) -> TaxonomyRevision:
        from rumen.taxonomy.audit.rollback import _rollback_revision

        return _rollback_revision(
            self._session, revision_id, audit_run_id=audit_run_id, actor=actor
        )

    def rollback_taxonomy_revision(
        self, revision_id: int, *, audit_run_id: str, actor: str = "system:taxonomy-audit"
    ) -> TaxonomyRollbackReceipt:
        with self._operation_session() as session:
            with self._commit_operation(session):
                row = SqlAlchemyCurationStore(session).legacy_rollback_revision(
                    revision_id, audit_run_id=audit_run_id, actor=actor
                )
            return {"revision_id": row.id, "reverts": row.reverts}

    def legacy_record_classification_review(
        self, **review: Unpack[ClassificationReviewInput]
    ) -> ClassificationCorrection:
        from rumen.taxonomy.corrections import _record_classification_review

        return _record_classification_review(self._session, **review)

    def record_classification_review(
        self, **review: Unpack[ClassificationReviewInput]
    ) -> ClassificationReviewReceipt:
        with self._operation_session() as session:
            with self._commit_operation(session):
                row = SqlAlchemyCurationStore(session).legacy_record_classification_review(**review)
            return {
                "id": row.id,
                "item_table": row.item_table,
                "item_id": row.item_id,
                "facet": row.facet,
                "action": row.action,
                "status": row.status,
            }

    @contextmanager
    def classification(self) -> Iterator[ClassificationOperations]:
        with ExitStack() as scope:
            session = self._bind
            if not isinstance(session, Session):
                session = scope.enter_context(Session(session))
            yield SqlAlchemyClassificationOperations(session)

    def classifier_snapshots(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        threshold: float | None = None,
    ) -> list[dict]:
        with ExitStack() as scope:
            session = self._bind
            if not isinstance(session, Session):
                session = scope.enter_context(Session(session))
            return _snapshots_in_range(session, since=since, until=until, threshold=threshold)

    @contextmanager
    def keyword_filter(self) -> Iterator[KeywordFilterOperations]:
        with ExitStack() as scope:
            session = self._bind
            if not isinstance(session, Session):
                session = scope.enter_context(Session(session))
            yield SqlAlchemyKeywordFilterOperations(session, scope)

    @contextmanager
    def grouping(self) -> Iterator[GroupingOperations]:
        with ExitStack() as scope:
            session = self._bind
            if not isinstance(session, Session):
                session = scope.enter_context(Session(session))
            operations = SqlAlchemyGroupingOperations(session, scope)
            yield operations
            if operations.items:
                session.commit()

    @contextmanager
    def ranking(self) -> Iterator[RankingOperations]:
        with self._operation_session() as session, batched_write_mode(session):
            yield SqlAlchemyRankingOperations(session)

    def find_digest(self, period_start: datetime, period_end: datetime) -> StoredDigest | None:
        with self._operation_session() as session:
            row = session.scalars(
                select(Digest).where(
                    Digest.period_start == period_start, Digest.period_end == period_end
                )
            ).first()
            return _stored_digest(row) if row is not None else None

    def find_digest_edition(
        self, period_start: datetime, period_end: datetime
    ) -> StoredDigestEdition | None:
        with self._operation_session() as session:
            row = session.scalar(_digest_edition_statement(period_start, period_end))
            return _stored_digest_edition(row) if row is not None else None

    def create_digest_edition(
        self,
        period_start: datetime,
        period_end: datetime,
        digest: RenderedDigest,
        *,
        content_sha256: str,
        idempotency_key: str,
    ) -> StoredDigestEdition:
        with self._operation_session() as session:
            insert = (
                postgres_insert
                if session.get_bind().dialect.name == "postgresql"
                else sqlite_insert
            )
            with self._commit_operation(session):
                session.execute(
                    insert(DigestEdition)
                    .values(
                        period_start=period_start,
                        period_end=period_end,
                        idempotency_key=idempotency_key,
                        subject=digest.subject,
                        html=digest.html,
                        text=digest.text,
                        content_sha256=content_sha256,
                    )
                    .on_conflict_do_nothing(index_elements=["period_start", "period_end"])
                )
            row = session.scalars(_digest_edition_statement(period_start, period_end)).one()
            return _stored_digest_edition(row)

    def record_attempt(self, edition_id: str) -> None:
        with self._operation_session() as session, self._commit_operation(session):
            result = session.execute(
                _pending_digest_edition(edition_id).values(attempts=DigestEdition.attempts + 1)
            )
            if not result.rowcount:
                raise DigestAlreadySent

    def record_failure(self, edition_id: str, error: str) -> None:
        """Persist a fixed diagnostic because adapter errors can contain request details."""
        with self._operation_session() as session, self._commit_operation(session):
            session.execute(
                _pending_digest_edition(edition_id)
                .where(DigestEdition.status != "failed")
                .values(status="failed", error="delivery failed")
            )

    def record_sent(self, edition_id: str, provider_message_id: str) -> None:
        with self._operation_session() as session, self._commit_operation(session):
            session.execute(
                _pending_digest_edition(edition_id).values(
                    status="sent",
                    error=None,
                    provider_message_id=provider_message_id,
                    sent_at=datetime.now(UTC),
                )
            )

    def digest_inputs(
        self, period_start: datetime, period_end: datetime, limit: int
    ) -> tuple[list[int], int]:
        with self._operation_session() as session:
            ids = list(
                session.scalars(
                    select(TopicEntity.id)
                    .where(topic_entity_not_fully_source_deleted())
                    .order_by(TopicEntity.rank_position.is_(None), TopicEntity.rank_position.asc())
                    .limit(limit)
                )
            )
            count = session.scalar(
                select(func.count(DroppedItem.id)).where(
                    DroppedItem.dropped_at >= period_start, DroppedItem.dropped_at < period_end
                )
            )
            return ids, count or 0

    def digest_topics(
        self, ids: Sequence[int], *, include_topic_labels: bool = False
    ) -> list[DigestTopic]:
        with self._operation_session() as session:
            return [
                _digest_topic(session, row, include_topic_labels=include_topic_labels)
                for entity_id in ids
                if (row := session.get(TopicEntity, entity_id)) is not None
            ]

    def save_digest(
        self,
        *,
        period_start: datetime,
        period_end: datetime,
        sections: dict,
        markdown: str,
        model_used: str,
        ranked_ids: Sequence[int],
        display_titles: dict[int, str],
    ) -> StoredDigest:
        with self._operation_session() as session:
            with self._commit_operation(session):
                for entity_id, title in display_titles.items():
                    entity = session.get(TopicEntity, entity_id)
                    if entity is not None:
                        entity.display_title = title
                row = Digest(
                    period_start=period_start,
                    period_end=period_end,
                    content_json=sections,
                    content_markdown=markdown,
                    model_used=model_used,
                )
                session.add(row)
                session.flush()
                for rank, entity_id in enumerate(ranked_ids):
                    session.add(
                        DigestEntity(digest_id=row.id, topic_entity_id=entity_id, rank=rank)
                    )
            return _stored_digest(row)

    def save_digest_polish(
        self, digest_id: int, *, sections: dict, markdown: str, model_used: str
    ) -> StoredDigest:
        with self._operation_session() as session:
            with self._commit_operation(session):
                row = session.get_one(Digest, digest_id)
                row.content_json = sections
                row.content_markdown = markdown
                row.model_used = model_used
                session.flush()
                receipt = _stored_digest(row)
            return receipt

    def digest_candidate_fingerprints(self, digest_id: int) -> list[str]:
        with self._operation_session() as session:
            return list(
                session.scalars(
                    select(BacklogCandidate.fingerprint)
                    .where(BacklogCandidate.digest_id == digest_id)
                    .order_by(BacklogCandidate.id)
                )
            )

    @contextmanager
    def backlog_mining(self) -> Iterator[BacklogMiningOperations]:
        with self._operation_session() as session:
            yield SqlAlchemyBacklogMiningOperations(session)

    def record_mining_alert(self, run_id: int | None, payload: dict[str, str | None]) -> None:
        with self._operation_session() as session:
            run = session.get(BacklogMiningRun, run_id) if run_id is not None else None
            if run is not None:
                run.error_payload = {**(run.error_payload or {}), **payload}
                session.commit()

    def list_backlog_candidates(
        self, *, state: str | None = None, include_drafts: bool = False
    ) -> list[CandidateSummary]:
        from rumen.backlog_mining.review import _list_candidates

        with self._operation_session() as session:
            return _list_candidates(session, state=state, include_drafts=include_drafts)

    def backlog_candidate_review(
        self, identifier: str, *, lock_id: int | None = None
    ) -> CandidateReview:
        from rumen.backlog_mining.review import _candidate_review

        with self._operation_session() as session:
            if lock_id is not None:
                if str(lock_id) != identifier or not isinstance(self._bind, Session):
                    raise ValueError("candidate lock requires a numeric ID in a review transaction")
                if session.get_bind().dialect.name == "sqlite":
                    session.execute(update(BacklogCandidate).where(False).values(state="draft"))
                else:
                    session.get(
                        BacklogCandidate, lock_id, with_for_update=True, populate_existing=True
                    )
            return _candidate_review(session, identifier)

    @contextmanager
    def backlog_review(
        self, *, write: bool = False, commit_on_promotion_error: bool = False
    ) -> Iterator[CurationStore]:
        from rumen.backlog_mining.promotion import PromotionError

        with self._operation_session() as session:
            try:
                yield SqlAlchemyCurationStore(session)
                if write:
                    session.commit()
            except ValueError as exc:
                if commit_on_promotion_error and isinstance(exc, PromotionError):
                    session.commit()
                else:
                    session.rollback()
                raise

    def backlog_review_target(self, identifier: str) -> BacklogReviewTarget:
        from rumen.backlog_mining.review import candidate_for_identifier

        with self._operation_session() as session:
            candidate = candidate_for_identifier(session, identifier)
            return BacklogReviewTarget(
                candidate.id,
                candidate.fingerprint,
                candidate.state,
                candidate.configuration_snapshot.get("task_store"),
                candidate.configuration_snapshot.get("task_store_path"),
                candidate.content_snapshot.get("release_priority"),
            )

    def render_backlog_candidate(
        self, candidate_id: int, *, allow_draft: bool = False, review_task: bool = False
    ) -> RenderedCandidate:
        from rumen.backlog_mining.repository import CandidateNotFoundError
        from rumen.backlog_mining.review import (
            APPROVED_CANDIDATE_STATES,
            CandidateRenderError,
            _render_candidate,
        )

        with self._operation_session() as session:
            candidate = session.get(BacklogCandidate, candidate_id)
            if candidate is None:
                raise CandidateNotFoundError(f"candidate {candidate_id} does not exist")
            allowed = (
                APPROVED_CANDIDATE_STATES | {"draft"} if allow_draft else APPROVED_CANDIDATE_STATES
            )
            if not review_task and candidate.state not in allowed:
                raise CandidateRenderError("only accepted or edited candidates can be rendered")
            return _render_candidate(session, candidate, review_task=review_task)

    def legacy_backlog_disposition(
        self,
        identifier: str,
        *,
        action: str,
        actor: str,
        rationale: str,
        payload: dict[str, Any] | None = None,
        review_id: str | None = None,
        expected_head: str | None = None,
        replacement_candidate_id: int | None = None,
        merge_target_candidate_id: int | None = None,
    ) -> BacklogCandidateDisposition:
        from rumen.backlog_mining.repository import CandidateRepository
        from rumen.backlog_mining.review import candidate_for_identifier

        session = self._session
        candidate = candidate_for_identifier(session, identifier)
        if review_id is not None:
            frame = session.scalar(
                select(BacklogCandidateDisposition).where(
                    BacklogCandidateDisposition.target_candidate_id == candidate.id,
                    BacklogCandidateDisposition.actor == actor,
                    BacklogCandidateDisposition.action_payload["review_id"].as_string()
                    == review_id,
                )
            )
            if frame is not None:
                return frame
            payload = {**(payload or {}), "review_id": review_id}
        return CandidateRepository(session).transition(
            candidate.id,
            action=action,
            actor=actor,
            rationale=rationale,
            payload=payload,
            expected_head=expected_head,
            replacement_candidate_id=replacement_candidate_id,
            merge_target_candidate_id=merge_target_candidate_id,
        )

    def record_backlog_disposition(
        self, identifier: str, **disposition: Unpack[BacklogDispositionInput]
    ) -> BacklogDispositionReceipt:
        with self._management_session() as session:
            frame = SqlAlchemyCurationStore(session).legacy_backlog_disposition(
                identifier, **disposition
            )
            return BacklogDispositionReceipt(
                frame.frame_id, frame.action, frame.target_candidate_id
            )

    def undo_backlog_disposition(
        self, fingerprint: str, *, actor: str, rationale: str
    ) -> BacklogDispositionReceipt:
        from rumen.backlog_mining.repository import CandidateRepository

        with self._management_session() as session:
            frame = CandidateRepository(session).undo(fingerprint, actor=actor, rationale=rationale)
            return BacklogDispositionReceipt(
                frame.frame_id, frame.action, frame.target_candidate_id
            )

    def redo_backlog_disposition(
        self, fingerprint: str, *, actor: str, rationale: str
    ) -> BacklogDispositionReceipt:
        from rumen.backlog_mining.repository import CandidateRepository

        with self._management_session() as session:
            frame = CandidateRepository(session).redo(fingerprint, actor=actor, rationale=rationale)
            return BacklogDispositionReceipt(
                frame.frame_id, frame.action, frame.target_candidate_id
            )

    @contextmanager
    def automatic_promotion_lock(
        self, operation_id: str, store_path: str, *, local_only: bool = False
    ) -> Iterator[None]:
        from rumen.backlog_mining.promotion import PromotionError

        with self._operation_session() as session:
            bind = session.get_bind()
            if not local_only and bind.dialect.name == "postgresql":
                with bind.connect() as connection:
                    connection.execute(
                        text("SELECT pg_advisory_lock(hashtextextended(:key, 0))"),
                        {"key": operation_id},
                    )
                    try:
                        yield
                    finally:
                        connection.execute(
                            text("SELECT pg_advisory_unlock(hashtextextended(:key, 0))"),
                            {"key": operation_id},
                        )
                return

        if fcntl is None:
            raise PromotionError("automatic promotion requires file locking on this platform")
        beads_path = Path(store_path) / ".beads"
        if not beads_path.is_dir():
            raise PromotionError("selected directory has no Beads store")
        lock_path = beads_path / ("rumen-" + sha256(operation_id.encode()).hexdigest() + ".lock")
        with lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise PromotionError("automatic promotion is already running; retry later") from exc
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def observe_promotion_link(
        self, candidate_id: int, observed: TaskInventoryItem
    ) -> ObservedPromotionLink:
        from rumen.backlog_mining.repository import CandidateTaskLinkRepository

        with self._management_session() as session:
            links = CandidateTaskLinkRepository(session)
            prior = next(
                (
                    link
                    for link in links.links_for_candidate(candidate_id)
                    if (link.task_store, link.external_task_key)
                    == (observed.task_store, observed.external_task_key)
                ),
                None,
            )
            link = links.upsert_link(
                candidate_id=candidate_id,
                task_store=observed.task_store,
                external_task_key=observed.external_task_key,
                observed=observed,
                closure_class=prior.closure_class if prior is not None else "unknown",
                closure_class_source=prior.closure_class_source if prior is not None else None,
            )
            return ObservedPromotionLink(
                link.task_store, link.external_task_key, link.closure_class
            )

    def record_promotion_link(
        self, candidate_id: int, task_store: str, task_id: str, role: str, operation_id: str
    ) -> PromotionTaskIdentity:
        from rumen.backlog_mining.repository import CandidateTaskLinkRepository

        with self._management_session() as session:
            link = CandidateTaskLinkRepository(session).upsert_link(
                candidate_id=candidate_id,
                task_store=task_store,
                external_task_key=task_id,
                relationship_role=role,
                operation_id=operation_id,
            )
            return {"task_store": link.task_store, "external_task_key": link.external_task_key}

    def claim_promotion(
        self,
        operation_id: str,
        *,
        candidate_id: int,
        actor: str,
        primitives: list[str],
        requested_payload: dict[str, Any],
    ) -> PromotionProgress:
        from rumen.backlog_mining.repository import CandidateTaskLinkRepository

        with self._operation_session() as session:
            attempt = CandidateTaskLinkRepository(session).begin_operation(
                operation_id=operation_id,
                candidate_id=candidate_id,
                actor=actor,
                primitives=primitives,
                requested_payload=requested_payload,
            )
            if attempt.state != "pending":
                return PromotionProgress(attempt.state, [], {})
            return PromotionProgress(
                attempt.state, deepcopy(attempt.step_receipts), dict(attempt.correlation_markers)
            )

    def checkpoint_promotion(
        self,
        operation_id: str,
        *,
        step_receipts: list[PromotionStepReceipt],
        correlation_markers: dict[str, str],
    ) -> None:
        from rumen.backlog_mining.repository import CandidateTaskLinkRepository

        with self._operation_session() as session:
            CandidateTaskLinkRepository(session).checkpoint_operation(
                operation_id, step_receipts=step_receipts, correlation_markers=correlation_markers
            )

    def complete_promotion(
        self,
        operation_id: str,
        *,
        selected_task_links: list[PromotionTaskIdentity],
        step_receipts: list[PromotionStepReceipt],
        before_observation: dict[str, Any] | None,
        after_observation: dict[str, Any] | None,
        correlation_markers: dict[str, str],
    ) -> PromotionResult:
        from rumen.backlog_mining.repository import CandidateTaskLinkRepository

        with self._operation_session() as session:
            completed = CandidateTaskLinkRepository(session).complete_operation(
                operation_id,
                selected_task_links=selected_task_links,
                step_receipts=step_receipts,
                before_observation=before_observation,
                after_observation=after_observation,
                correlation_markers=correlation_markers,
            )
            return {"operation_id": completed.operation_id, "state": completed.state}

    def fail_promotion(self, operation_id: str, *, error: str) -> None:
        from rumen.backlog_mining.repository import CandidateTaskLinkRepository

        with self._operation_session() as session:
            CandidateTaskLinkRepository(session).fail_operation(
                operation_id, error_payload={"error": error}
            )

    def save_digest_markdown(self, digest_id: int, markdown: str | None) -> None:
        with self._operation_session() as session, self._commit_operation(session):
            if markdown is not None:
                session.get_one(Digest, digest_id).content_markdown = markdown

    def title_candidates(self, threshold: float, limit: int) -> tuple[int, list[int]]:
        eligible = _eligible_for_title(threshold)
        with self._operation_session() as session:
            count = session.scalar(select(func.count(TopicEntity.id)).where(*eligible)) or 0
            ids = list(
                session.scalars(
                    select(TopicEntity.id)
                    .where(*eligible)
                    .order_by(
                        TopicEntity.rank_position.is_(None),
                        TopicEntity.rank_position,
                        TopicEntity.id,
                    )
                    .limit(min(count, limit))
                )
            )
            return count, ids

    def title_candidate(self, entity_id: int, threshold: float) -> DigestTopic | None:
        with self._operation_session() as session:
            row = session.scalar(
                select(TopicEntity).where(
                    TopicEntity.id == entity_id, *_eligible_for_title(threshold)
                )
            )
            return _digest_topic(session, row) if row is not None else None

    def save_generated_title(
        self, entity_id: int, updated_at: datetime, threshold: float, title: str
    ) -> bool:
        with self._operation_session() as session:
            written = session.execute(
                update(TopicEntity)
                .where(
                    TopicEntity.id == entity_id,
                    TopicEntity.updated_at == updated_at,
                    *_eligible_for_title(threshold),
                )
                .values(display_title=title)
            )
            session.commit()
            return written.rowcount == 1

    def legacy_digest(self, digest_id: int) -> Digest:
        return self._session.get_one(Digest, digest_id)

    def load_or_seed_profile(self) -> InterestProfile:
        with self._operation_session() as session:
            profile = _load_or_seed_profile(session)
            if not isinstance(self._bind, Session):
                session.commit()
            return profile

    @contextmanager
    def feed_surface(self, *, write: bool = False) -> Iterator[CurationStore]:
        scope = self.session() if write else self._operation_session()
        with scope as session:
            yield SqlAlchemyCurationStore(session)

    @contextmanager
    def _management_session(self) -> Iterator[Session]:
        if isinstance(self._bind, Session):
            yield self._bind
        else:
            with self.session() as session:
                yield session

    def related_items(
        self,
        item_id: int,
        *,
        hops: int = 3,
        expansion: int = 10,
        limit: int = 10,
        relationship: str | None = None,
    ) -> dict | None:
        for name, value in (("hops", hops), ("expansion", expansion), ("limit", limit)):
            if type(value) is not int or not 1 <= value <= GRAPH_LIMITS[name]:
                raise ValueError(f"{name} must be between 1 and {GRAPH_LIMITS[name]}")
        if relationship is not None and relationship not in GRAPH_RELATIONSHIPS:
            raise ValueError("unknown graph relationship")
        if not 0 < item_id <= 2**63 - 1:
            return None
        with self._operation_session() as session:
            if not session.in_transaction() and session.get_bind().dialect.name == "postgresql":
                session.connection(execution_options={"isolation_level": "REPEATABLE READ"})
            return _RelatedItems(session, expansion, relationship).read(item_id, hops, limit)

    def feed_items(
        self,
        *,
        view_name: str | None = None,
        category: str | None = None,
        source: str | None = None,
        since: datetime | None = None,
        limit: int | None = None,
        query: str | None = None,
        sort_by: str | None = None,
        include_feedback: bool = False,
    ) -> FeedItemPage:
        with self._operation_session() as session:
            items = _filter_items(
                session,
                view_name=view_name,
                category=category,
                source=source,
                since=since,
                limit=limit,
                query=query,
                sort_by=sort_by,
            )
            feedback = _get_item_feedback(session, items) if include_feedback else {}
            return FeedItemPage([_feed_item_row(item) for item in items], feedback)

    def latest_digest(self) -> StoredDigest | None:
        with self._operation_session() as session:
            row = session.scalars(
                select(Digest).order_by(Digest.generated_at.desc(), Digest.id.desc()).limit(1)
            ).first()
            return _stored_digest(row) if row is not None else None

    def feed_status(self) -> FeedStatus:
        with self._operation_session() as session:
            runs = session.scalars(select(FeedRun).order_by(FeedRun.started_at.desc()).limit(20))
            maintenance = session.scalars(
                select(SourceMaintenanceRun)
                .order_by(SourceMaintenanceRun.started_at.desc())
                .limit(20)
            )
            return {
                "runs": [
                    {
                        "source": row.source,
                        "status": row.status,
                        "high_water_mark": row.high_water_mark,
                        "error_message": row.error_message,
                    }
                    for row in runs
                ],
                "maintenance": [
                    {
                        "source": row.source,
                        "status": row.status,
                        "items_checked": row.items_checked,
                        "items_purged": row.items_purged,
                    }
                    for row in maintenance
                ],
                "stale_views": [
                    {"name": view.name, "concept_ids": sorted(stale_ids)}
                    for view in _list_views(session)
                    if (stale_ids := stale_facet_concept_ids(session, view.filter_json))
                ],
            }

    def feed_health_snapshot(self, window_start: datetime) -> FeedHealthSnapshot:
        with self._operation_session() as session:
            names = session.scalars(
                select(FeedRun.source)
                .where(FeedRun.started_at >= window_start)
                .distinct()
                .order_by(FeedRun.source)
            ).all()
            sources = []
            for name in names:
                last_ok = session.scalar(
                    select(func.max(FeedRun.started_at)).where(
                        FeedRun.source == name, FeedRun.status == "completed"
                    )
                )
                last_status = session.scalar(
                    select(FeedRun.status)
                    .where(FeedRun.source == name)
                    .order_by(FeedRun.started_at.desc())
                    .limit(1)
                )
                sources.append(SourceHealthState(name, last_ok, last_status))
            digest_at = session.scalar(select(func.max(Digest.generated_at)))
            return FeedHealthSnapshot(sources, digest_at)

    def list_views(self) -> list[SavedView]:
        with self._operation_session() as session:
            return [_saved_view(row) for row in _list_views(session)]

    def create_view(self, name: str, *, category: str = "", source: str = "") -> SavedView:
        with self._management_session() as session:
            return _saved_view(_create_view(session, name, category=category, source=source))

    def rename_view(self, view_id: int, name: str) -> SavedView:
        with self._management_session() as session:
            return _saved_view(_rename_view(session, view_id, name))

    def delete_view(self, view_id: int) -> None:
        with self._management_session() as session:
            _delete_view(session, view_id)

    def list_keywords(self) -> list[ManagedKeyword]:
        with self._operation_session() as session:
            return [_managed_keyword(row) for row in _list_keywords(session)]

    def save_keyword(
        self, keyword: str, keyword_type: str, *, keyword_id: int | None = None
    ) -> ManagedKeyword:
        with self._management_session() as session:
            return _managed_keyword(
                _save_keyword(session, keyword, keyword_type, keyword_id=keyword_id)
            )

    def remove_keyword(self, keyword_id: int) -> None:
        with self._management_session() as session:
            _remove_keyword(session, keyword_id)

    def rate_feed_item(self, item_id: int, rating: int) -> tuple[FeedItemRow, ItemFeedback]:
        with self._operation_session() as session:
            item = session.get(FeedItem, item_id)
            if item is None:
                raise FeedItemNotFoundError("Item not found")
            if item.topic_entity_id is None:
                raise ValueError("Item has no topic entity")
            SqlAlchemyCurationStore(session).rate_feed_entity(item.topic_entity_id, rating)
            return _feed_item_row(item), _get_item_feedback(session, [item])

    def rate_feed_entity(self, entity_id: int, rating: int) -> RatingReceipt:
        if rating not in (-1, 0, 1):
            raise ValueError("rating must be -1, 0, or 1")
        with self._operation_session() as session:
            entity = session.get(TopicEntity, entity_id)
            if entity is None:
                raise ValueError(f"no such topic entity: {entity_id}")

            profile = _load_or_seed_profile(session)
            session.add(FeedFeedback(topic_entity_id=entity_id, rating=rating))
            if entity.embedding is not None:
                profile.update(decode_embedding(entity.embedding), rating)
                profile_row = session.scalars(select(InterestProfileRow)).one()
                profile_row.centroid = encode_embedding(profile.centroid)
            session.commit()
        return {"topic_entity_id": entity_id, "rating": rating}

    def recall_vector(
        self,
        query: Sequence[float] | np.ndarray,
        *,
        limit: int,
        eligible_ids: Sequence[int] | None = None,
    ) -> list[VectorRecallHit]:
        vector = np.asarray(query, dtype=np.float32)
        if vector.shape != (EMBEDDING_DIM,) or not np.isfinite(vector).all():
            raise ValueError(f"query vector must contain {EMBEDDING_DIM} finite values")
        if limit < 0:
            raise ValueError("recall limit must be nonnegative")
        stmt = select(TopicEntity.id, TopicEntity.embedding).where(
            topic_entity_not_fully_source_deleted(), TopicEntity.embedding.is_not(None)
        )
        if eligible_ids is not None:
            stmt = stmt.where(TopicEntity.id.in_(eligible_ids))
        with self._operation_session() as session:
            hits = [
                VectorRecallHit(entity_id, score)
                for entity_id, blob in session.execute(stmt)
                if (score := cosine_similarity(vector, decode_embedding(blob))) > 0.0
            ]
        hits.sort(key=lambda hit: (-hit.score, hit.entity_id))
        return hits[:limit]

    def recall_text(
        self,
        query: str,
        *,
        limit: int,
        category: str | None = None,
        source: str | None = None,
        since: datetime | None = None,
    ) -> list[int]:
        if limit < 0:
            raise ValueError("recall limit must be nonnegative")
        with self._operation_session() as session:
            stmt = _filtered_items_statement(
                session,
                category=category,
                source=source,
                since=since,
                limit=limit,
                query=query,
                sort_by="published_at",
            )
            return list(session.scalars(stmt.with_only_columns(FeedItem.id)))

    def split_group_item(self, item_id: int) -> int:
        if isinstance(self._bind, Session):
            return self._split_group_item_by_id(item_id)
        with self.session() as session:
            return SqlAlchemyCurationStore(session)._split_group_item_by_id(item_id)

    def _split_group_item_by_id(self, item_id: int) -> int:
        item = self._session.get(FeedItem, item_id)
        if item is None:
            raise ValueError(f"Feed item {item_id} does not exist")
        return self.legacy_split_group_item(item).id

    def legacy_split_group_item(self, item: FeedItem) -> TopicEntity:
        return _unmerge_item(self._session, item)

    def reject_group_pair(self, entity_a_id: int, entity_b_id: int, *, resolved_by: str) -> None:
        if isinstance(self._bind, Session):
            _record_non_duplicate(self._bind, entity_a_id, entity_b_id, resolved_by=resolved_by)
            return
        with self.session() as session:
            _record_non_duplicate(session, entity_a_id, entity_b_id, resolved_by=resolved_by)

    @property
    def _session(self) -> Session:
        assert isinstance(self._bind, Session)
        return self._bind

    def last_completed_context(self, source: str) -> tuple[datetime | None, dict | None]:
        row = self._session.execute(
            select(FeedRun.high_water_mark, FeedRun.source_state)
            .where(FeedRun.source == source, FeedRun.status == "completed")
            .order_by(FeedRun.started_at.desc())
            .limit(1)
        ).one_or_none()
        if row is None:
            return None, None
        hwm, state = row
        return datetime.fromisoformat(hwm) if hwm else None, deepcopy(state)

    def start_ingest_run(self, source: str, started_at: datetime) -> IngestRun:
        """Flush the running row so it commits with the first batch."""
        row = FeedRun(source=source, started_at=started_at, status="running")
        self._session.add(row)
        self._session.flush()
        self._run = row
        if self._retained_ingest_runs is not None:
            self._retained_ingest_runs[row.id] = row
        return IngestRun(row.id, source, started_at)

    def append_ingest_batch(
        self,
        source: str,
        items: Sequence[RawItem],
        *,
        offset: int,
        cursor: datetime | None,
        batch_size: int,
    ) -> AppendBatch:
        session = self._session
        inserted = 0
        for index in range(offset, len(items)):
            item = items[index]
            if cursor is None or item.published_at > cursor:
                cursor = item.published_at
            if is_x_derived(source):
                exists = session.scalars(
                    select(FeedItem.id).where(
                        FeedItem.source_id == item.source_id,
                        or_(
                            FeedItem.source == source,
                            and_(
                                FeedItem.status == "active",
                                FeedItem.source_deleted_at.is_(None),
                                x_derived_source_clause(),
                            ),
                        ),
                    )
                ).first()
            else:
                exists = session.scalars(
                    select(FeedItem.id).where(
                        FeedItem.source == source, FeedItem.source_id == item.source_id
                    )
                ).first()
            if exists:
                continue
            session.add(
                FeedItem(
                    source=source,
                    source_id=item.source_id,
                    url=item.url,
                    canonical_url=None,
                    title=item.title,
                    content=item.content,
                    author=item.author,
                    published_at=item.published_at,
                    category=item.category,
                    categories=item.categories,
                    domains=item.domains,
                    link_metadata=item.metadata or None,
                )
            )
            inserted += 1
            if inserted % batch_size == 0:
                session.commit()
                return AppendBatch(index + 1, inserted, cursor)
        return AppendBatch(len(items), inserted, cursor)

    def apply_source_changes(
        self,
        source: str,
        changes: Sequence[SourceChange],
        *,
        offset: int,
        applied: int,
        batch_size: int,
    ) -> tuple[int, int]:
        """Return the next offset and cumulative applied count at the existing commit boundary."""
        session = self._session
        for index in range(offset, len(changes)):
            change = changes[index]
            row = session.scalars(
                select(FeedItem).where(
                    FeedItem.source == source, FeedItem.source_id == change.source_id
                )
            ).first()
            if change.operation == "tombstone":
                if row is not None:
                    row.source_deleted_at = change.occurred_at
                    row.source_last_seen_at = change.occurred_at
                    row.source_revision_digest = change.revision_digest
                    row.status = "deleted"
            elif row is None:
                item = change.item
                assert item is not None
                session.add(
                    FeedItem(
                        source=source,
                        source_id=change.source_id,
                        url=item.url,
                        canonical_url=None,
                        title=item.title,
                        content=item.content,
                        author=item.author,
                        published_at=item.published_at,
                        category=item.category,
                        categories=item.categories,
                        domains=item.domains,
                        link_metadata=item.metadata or None,
                        source_revision_digest=change.revision_digest,
                        source_last_seen_at=change.occurred_at,
                    )
                )
                applied += 1
            else:
                row.source_last_seen_at = change.occurred_at
                if row.source_revision_digest != change.revision_digest:
                    assert change.item is not None
                    _set_item_projection(row, change.item)
                    row.source_revision_digest = change.revision_digest
                    applied += 1
                row.source_deleted_at = None
                row.status = "active"
            if row is not None and row.topic_entity_id is not None:
                from rumen.grouping.merge import recompute_entity

                entity = session.get(TopicEntity, row.topic_entity_id)
                if entity is not None:
                    recompute_entity(session, entity)
            if applied and applied % batch_size == 0:
                session.commit()
                return index + 1, applied
        return len(changes), applied

    def finish_ingest_run(self, run: IngestRun, *, write_diagnostics: bool = False) -> None:
        """Publish the final batch and cursor together. Replay skips prior committed rows."""
        row = self._run
        assert row is not None
        row.items_fetched = run.items_fetched
        row.items_passed_filter = run.items_passed_filter
        row.high_water_mark = run.high_water_mark
        row.completed_at = run.completed_at
        row.status = run.status
        row.error_message = run.error_message
        if run.source_state is not None:
            row.source_state = run.source_state
        if run.diagnostics is not None or write_diagnostics:
            row.diagnostics = run.diagnostics
        self._session.commit()

    def legacy_ingest_run(self, run_id: int | None = None) -> FeedRun:
        """Return the ORM row for legacy Session-taking callers."""
        if run_id is not None:
            assert self._retained_ingest_runs is not None
            return self._retained_ingest_runs[run_id]
        assert self._run is not None
        return self._run

    def reconcile_youtube_membership(
        self,
        source: str,
        playlist_id: str,
        video_ids: AbstractSet[str],
        *,
        transcripts_enabled: bool,
        now: datetime,
    ) -> tuple[int, int]:
        session = self._session
        created = removed = 0
        source_items = list(session.scalars(select(FeedItem).where(FeedItem.source == source)))
        existing = {
            state.video_id: state
            for state in session.scalars(
                select(YouTubeVideoState).where(YouTubeVideoState.playlist_id == playlist_id)
            )
        }
        for item in source_items:
            state = existing.get(item.source_id)
            if state is None:
                state = YouTubeVideoState(
                    feed_item_id=item.id,
                    playlist_id=playlist_id,
                    video_id=item.source_id,
                    membership_status="current" if item.source_id in video_ids else "removed",
                    last_seen_in_playlist_at=now if item.source_id in video_ids else None,
                    metadata_refreshed_at=now,
                    transcript_status="pending" if transcripts_enabled else "disabled",
                )
                session.add(state)
                created += 1
            elif item.source_id in video_ids:
                state.membership_status = "current"
                state.last_seen_in_playlist_at = now
        for video_id, state in existing.items():
            if video_id not in video_ids and state.membership_status != "removed":
                state.membership_status = "removed"
                removed += 1
        session.commit()
        return created, removed

    def due_youtube_metadata(self, playlist_id: str, due_before: datetime) -> list[tuple[int, str]]:
        rows = self._session.execute(
            select(YouTubeVideoState.id, YouTubeVideoState.video_id).where(
                YouTubeVideoState.playlist_id == playlist_id,
                (YouTubeVideoState.metadata_refreshed_at.is_(None))
                | (YouTubeVideoState.metadata_refreshed_at <= due_before),
            )
        )
        return [(state_id, video_id) for state_id, video_id in rows]

    def apply_youtube_metadata(
        self, state_ids: Sequence[int], details: dict[str, dict] | None, now: datetime
    ) -> int:
        session = self._session
        states = {
            state.id: state
            for state in session.scalars(
                select(YouTubeVideoState).where(YouTubeVideoState.id.in_(state_ids))
            )
        }
        refreshed = 0
        for state_id in state_ids:
            state = states.get(state_id)
            if state is None:
                raise ObjectDeletedError(None, f"YouTube video state {state_id} was deleted")
            detail = details.get(state.video_id) if details is not None else None
            if detail is None:
                state.metadata_refresh_error = (
                    "youtube_refresh_failed" if details is None else "youtube_detail_unavailable"
                )
                item = session.get(FeedItem, state.feed_item_id)
                if item is not None and _metadata_is_expired(state, now):
                    _clear_expired_provider_fields(session, item, state)
                continue
            item = session.get(FeedItem, state.feed_item_id)
            if item is None:
                continue
            changed = _apply_detail(item, detail, now)
            state.metadata_refreshed_at = now
            state.metadata_refresh_error = None
            if changed:
                requeue_source_refresh(session, item)
            refreshed += 1
        session.commit()
        return refreshed

    def due_youtube_transcripts(self, playlist_id: str, now: datetime) -> list[tuple[int, str]]:
        rows = self._session.execute(
            select(YouTubeVideoState.id, YouTubeVideoState.video_id).where(
                YouTubeVideoState.playlist_id == playlist_id,
                YouTubeVideoState.transcript_status.in_(("pending", "retry", "not_found")),
                (YouTubeVideoState.transcript_next_attempt_at.is_(None))
                | (YouTubeVideoState.transcript_next_attempt_at <= now),
            )
        )
        return [(state_id, video_id) for state_id, video_id in rows]

    def record_youtube_transcript_failure(
        self,
        state_id: int,
        status: Literal["not_found", "blocked", "retry"],
        error: str,
        now: datetime,
        *,
        retry_limit: int,
        recheck_days: int,
    ) -> str:
        state = self._youtube_state(state_id)
        state.last_error_code = error
        if status == "not_found":
            state.transcript_next_attempt_at = now + timedelta(days=recheck_days)
        elif status == "retry":
            state.transcript_attempts += 1
            if state.transcript_attempts >= retry_limit:
                status = "blocked"
            else:
                state.transcript_next_attempt_at = now + timedelta(
                    hours=2**state.transcript_attempts
                )
        state.transcript_status = status
        self._session.commit()
        return status

    def save_youtube_transcript(
        self,
        state_id: int,
        track: TranscriptTrack,
        provider_name: str,
        provider_version: str,
        now: datetime,
    ) -> bool:
        session = self._session
        state = self._youtube_state(state_id)
        item = session.get(FeedItem, state.feed_item_id)
        source = f"youtube_transcript:{state.playlist_id}"
        transcript = session.scalar(
            select(FeedItem).where(FeedItem.source == source, FeedItem.source_id == state.video_id)
        )
        created = transcript is None
        if transcript is None:
            transcript = FeedItem(
                source=source,
                source_id=state.video_id,
                url=item.url,
                title=item.title,
                content=track.text,
                author=item.author,
                published_at=item.published_at,
                link_metadata={
                    "playlist_id": state.playlist_id,
                    "provider": provider_name,
                    "provider_version": provider_version,
                    "language": track.language,
                    "kind": track.kind,
                    "fetched_at": now.astimezone(UTC).isoformat(),
                },
            )
            session.add(transcript)
            session.flush()
        state.transcript_status = "succeeded"
        state.transcript_feed_item_id = transcript.id
        state.transcript_provider = f"{provider_name}:{provider_version}"
        state.transcript_language = track.language
        state.transcript_kind = track.kind
        state.transcript_fetched_at = now
        state.transcript_next_attempt_at = None
        state.last_error_code = None
        session.commit()
        return created

    def start_source_maintenance(self, source: str, started_at: datetime) -> int:
        row = SourceMaintenanceRun(source=source, started_at=started_at, status="running")
        self._session.add(row)
        self._session.flush()
        self._maintenance_run = row
        return row.id

    def purge_expired_reddit(self, source: str, cutoff: datetime) -> int:
        """Commit expiry independently of the provider revalidation that follows."""
        from rumen.reddit_retention import _purge_items

        session = self._session
        items = list(
            session.scalars(
                select(FeedItem).where(FeedItem.source == source, FeedItem.published_at < cutoff)
            )
        )
        _purge_items(session, items)
        session.commit()
        return len(items)

    def reddit_revalidation_ids(self, source: str) -> list[tuple[int, str]]:
        rows = self._session.execute(
            select(FeedItem.id, FeedItem.source_id).where(FeedItem.source == source)
        )
        return [(item_id, source_id) for item_id, source_id in rows]

    def finish_reddit_maintenance(
        self,
        run_id: int,
        removed: Sequence[int],
        checked: int,
        expired: int,
        reasons: dict[str, int],
        completed_at: datetime,
    ) -> None:
        from rumen.reddit_retention import _purge_items

        session = self._session
        run = self.legacy_maintenance_run()
        assert run.id == run_id
        run.items_checked = checked
        if removed:
            items = {
                item.id: item
                for item in session.scalars(select(FeedItem).where(FeedItem.id.in_(removed)))
            }
            _purge_items(session, [items[item_id] for item_id in removed if item_id in items])
        run.items_purged = expired + len(removed)
        run.reason_counts = reasons
        run.status = "completed"
        run.completed_at = completed_at
        session.commit()

    def fail_reddit_maintenance(
        self, run_id: int, expired: int, reasons: dict[str, int], completed_at: datetime
    ) -> bool:
        session = self._session
        session.rollback()
        run = session.get(SourceMaintenanceRun, run_id)
        if run is None:
            return False
        self._maintenance_run = run
        run.status = "failed"
        run.completed_at = completed_at
        run.items_purged = expired
        run.reason_counts = reasons
        run.error_message = "Reddit lifecycle maintenance failed"
        session.commit()
        return True

    def legacy_maintenance_run(self) -> SourceMaintenanceRun:
        assert self._maintenance_run is not None
        return self._maintenance_run

    def terminate_reddit_source(self, source: str) -> int:
        from rumen.reddit_retention import _purge_items

        session = self._session
        items = list(session.scalars(select(FeedItem).where(FeedItem.source == source)))
        _purge_items(session, items)
        session.execute(delete(DroppedItem).where(DroppedItem.source == source))
        session.execute(delete(FeedRun).where(FeedRun.source == source))
        session.execute(delete(SourceMaintenanceRun).where(SourceMaintenanceRun.source == source))
        session.commit()
        return len(items)

    def _youtube_state(self, state_id: int) -> YouTubeVideoState:
        state = self._session.get(YouTubeVideoState, state_id)
        if state is None:
            raise ObjectDeletedError(None, f"YouTube video state {state_id} was deleted")
        return state


GRAPH_LIMITS = {"hops": 4, "expansion": 20, "limit": 100}
_SKOS_EDGES = ("broader", "narrower", "related", "broadMatch", "closeMatch", "exactMatch", "useFor")
GRAPH_RELATIONSHIPS = ("links_to", "about", "provenance", "has_byline", *_SKOS_EDGES)
_GRAPH_SOURCE_FIELDS = (
    FeedItem.id,
    FeedItem.source,
    FeedItem.source_id,
    FeedItem.status,
    FeedItem.source_deleted_at,
    FeedItem.url,
    FeedItem.author,
    FeedItem.content,
    FeedItem.link_metadata,
    FeedItem.source_revision_digest,
)
_GRAPH_ACTIVE = (FeedItem.status == "active") & FeedItem.source_deleted_at.is_(None)
_GRAPH_CURRENT_ASSIGNMENT = or_(
    FeedItem.source_revision_digest.is_(None),
    FeedItem.source_last_seen_at.is_(None),
    FeedItem.facets_classified_at.is_not(None),
    ItemConcept.method.startswith("human:"),
)
_OBS = GraphObservation.__table__
_LINK_IN_TEXT = re.compile(r"""https?://[^\s<>"'\])]+""")
_BYLINE_ROLES = {
    "paperpile": "author",
    "hf_daily": "author",
    "rss_atom": "author",
    "github_stars": "owner",
    "github_stars_list": "owner",
    "github_repositories": "owner",
    "spotify_podcasts": "show",
    "youtube_playlist": "uploader",
    "youtube_transcript": "uploader",
    "hn": "submitter",
    "reddit": "submitter",
}
_MEDIA_TYPES = {
    "paperpile": "paper",
    "hf_daily": "paper",
    "github_stars": "repository",
    "github_stars_list": "repository",
    "github_repositories": "repository",
    "spotify_podcasts": "podcast",
    "youtube_playlist": "video",
    "youtube_transcript": "transcript",
    "hn": "discussion",
    "reddit": "discussion",
}


def _graph_url(url: str) -> str | None:
    try:
        parts = urlsplit(url)
        if parts.scheme in {"http", "https"} and parts.hostname and parts.username is None:
            canonical = canonicalize_url(url)
            if len(canonical.encode()) <= 1024:
                return canonical
    except ValueError:
        return None
    return None


def _graph_metadata(item) -> dict:
    return item.link_metadata if isinstance(item.link_metadata, dict) else {}


def _graph_identity(item) -> str | None:
    source_kind = item.source.partition(":")[0]
    if source_kind == "hn":
        return f"https://news.ycombinator.com/item?id={quote(item.source_id, safe='')}"
    if source_kind == "reddit":
        permalink = _graph_metadata(item).get("permalink")
        if isinstance(permalink, str) and permalink.startswith("/r/"):
            return _graph_url(urljoin("https://www.reddit.com", permalink))
        return None
    return _graph_url(item.url)


def _graph_observation_values(item) -> set[tuple[str, str, str, str | None]]:
    values = set()
    identity = _graph_identity(item)
    if identity:
        values.add(("identity", identity, "url", None))
    metadata = _graph_metadata(item)
    source_kind = item.source.partition(":")[0]
    if source_kind == "hf_daily" and isinstance(metadata.get("authors"), list):
        bylines = [
            author.get("name") if isinstance(author, dict) else author
            for author in metadata["authors"]
        ]
    elif source_kind == "paperpile":
        bylines = (item.author or "").split("; ")
    else:
        bylines = [item.author]
    role = _BYLINE_ROLES.get(source_kind)
    if source_kind == "reddit" and metadata.get("kind") == "comment":
        role = "commenter"
    for name in bylines:
        if isinstance(name, str) and name.strip() and len(name.encode()) <= 1024:
            values.add(("has_byline", name, "author", role))

    content = item.content or ""
    if source_kind == "paperpile":
        content = content.partition("\n\n[Exported notes]\n")[0]
    candidates = {
        "text": [match.group().rstrip(".,;:!?") for match in _LINK_IN_TEXT.finditer(content)],
        "links": metadata.get("links"),
        "github_urls": metadata.get("github_urls"),
        "github_repo": [metadata.get("github_repo")],
        "project_page": [metadata.get("project_page")],
    }
    if identity and source_kind in {"hn", "reddit"}:
        candidates["url"] = [item.url]
    for method, raw_urls in candidates.items():
        if not isinstance(raw_urls, list):
            continue
        for raw_url in raw_urls:
            if isinstance(raw_url, str) and (url := _graph_url(raw_url)) and url != identity:
                values.add(("links_to", url, method, None))
    return values


def reconcile_graph_observations(connection: Connection, pointer_id: int) -> None:
    item = connection.execute(select(*_GRAPH_SOURCE_FIELDS).where(FeedItem.id == pointer_id)).one()
    _publish_observations(connection, item)


def _publish_observations(connection: Connection, item, *, backfill: bool = False) -> None:
    excluded = is_x_derived(item.source)
    live = not excluded and item.status == "active" and item.source_deleted_at is None
    values = _graph_observation_values(item) if live else set()
    revision = (
        item.source_revision_digest
        or sha256(json.dumps(sorted(values), ensure_ascii=False).encode()).hexdigest()
    )
    active = (
        connection.execute(
            select(_OBS).where(_OBS.c.pointer_id == item.id, _OBS.c.retracted_at.is_(None))
        ).all()
        if not backfill
        else []
    )
    retained = set()
    retracted = []
    for row in active:
        key = (row.kind, row.value, row.method, row.role)
        if row.revision == revision and key in values:
            retained.add(key)
        else:
            retracted.append(row.id)
    now = datetime.now(UTC)
    if retracted:
        reason = (
            "source_revised" if live else "source_ineligible" if excluded else "source_inactive"
        )
        connection.execute(
            _OBS.update()
            .where(_OBS.c.id.in_(retracted))
            .values(retracted_at=now, retraction_reason=reason)
        )
    added = sorted(values - retained)
    if added:
        connection.execute(
            _OBS.insert(),
            [
                {
                    "pointer_id": item.id,
                    "revision": revision,
                    "kind": kind,
                    "value": value,
                    "method": method,
                    "role": role,
                    "observed_at": now,
                }
                for kind, value, method, role in added
            ],
        )


def _graph_source_filter(executor: Connection | Session) -> ColumnElement[bool]:
    sources = executor.scalars(select(FeedItem.source).distinct())
    eligible = [source for source in sources if not is_x_derived(source)]
    return FeedItem.source.in_(eligible) & _GRAPH_ACTIVE


def backfill_graph_observations(connection: Connection, *, source_kind: str | None = None) -> None:
    eligible = _graph_source_filter(connection)
    if source_kind is not None:
        eligible &= (FeedItem.source == source_kind) | FeedItem.source.startswith(
            f"{source_kind}:", autoescape=True
        )
    statement = select(*_GRAPH_SOURCE_FIELDS).where(eligible).order_by(FeedItem.id).limit(500)
    last_id = 0
    while batch := connection.execute(statement.where(FeedItem.id > last_id)).all():
        for item in batch:
            _publish_observations(connection, item, backfill=source_kind is None)
        last_id = batch[-1].id


@dataclass(frozen=True)
class _GraphNode:
    kind: str
    id: int
    identity: str = ""

    @property
    def key(self) -> str:
        if self.identity:
            digest = sha256(f"{self.id}\0{self.identity}".encode()).hexdigest()
            return f"{self.kind}:{digest}"
        return f"{self.kind}:{self.id}"


def _graph_edge(kind: str, origin: _GraphNode, target: _GraphNode, *evidence: dict) -> dict:
    return {"type": kind, "from": origin.key, "to": target.key, "evidence": list(evidence)}


class _RelatedItems:
    def __init__(self, session: Session, expansion: int, relationship: str | None) -> None:
        self.session = session
        self.expansion = expansion
        self.types = {relationship} if relationship else set(GRAPH_RELATIONSHIPS)
        self.eligible = _graph_source_filter(session)
        self.topic_active = (SkosConcept.facet == "topic") & (SkosConcept.status == "active")
        self.observations = select(GraphObservation).where(GraphObservation.retracted_at.is_(None))

    def read(self, item_id: int, hops: int, limit: int) -> dict | None:
        seed = self._pointer(item_id)
        if seed is None:
            return None
        start = _GraphNode("feed_item", seed.id)
        seed_identity = _graph_identity(seed)
        queue = deque([(start, [])])
        visited = {start}
        first_edges = list(self._pointer_neighbors(start, seed))
        result = {"results": [], "relationships": [edge for _, edge in first_edges]}
        while queue:
            node, path = queue.popleft()
            for neighbor, edge in first_edges if node == start else self._neighbors(node):
                if neighbor in visited or neighbor.kind == "byline":
                    continue
                visited.add(neighbor)
                next_path = [*path, edge]
                if neighbor.kind == "feed_item":
                    item = self._pointer(neighbor.id)
                    if item is None:
                        continue
                    if not seed_identity or _graph_identity(item) != seed_identity:
                        result["results"].append(
                            {
                                "id": item.id,
                                "title": item.title,
                                "media_type": _MEDIA_TYPES.get(
                                    item.source.partition(":")[0], "article"
                                ),
                                "path": next_path,
                            }
                        )
                        if len(result["results"]) == limit:
                            return result
                if len(next_path) < hops:
                    queue.append((neighbor, next_path))
        return result

    def _pointer(self, item_id: int) -> FeedItem | None:
        return self.session.scalar(select(FeedItem).where(self.eligible, FeedItem.id == item_id))

    def _neighbors(self, node: _GraphNode) -> Iterator[tuple[_GraphNode, dict]]:
        if node.kind == "feed_item":
            item = self._pointer(node.id)
            if item is not None:
                yield from self._pointer_neighbors(node, item)
        elif node.kind == "skos_concept":
            yield from self._concept_neighbors(node)
        else:
            yield from self._group_neighbors(node)

    def _pointer_neighbors(self, node: _GraphNode, item: FeedItem):
        yield from islice(self._pointer_edges(node, item), self.expansion)

    def _pointer_edges(self, node: _GraphNode, item: FeedItem):
        identity = _graph_identity(item)
        if "links_to" in self.types:
            yield from self._link_neighbors(node, identity)
        if "about" in self.types:
            statement = (
                select(ItemConcept, SkosConcept.pref_label)
                .join(FeedItem, FeedItem.id == ItemConcept.item_id)
                .join(SkosConcept, SkosConcept.id == ItemConcept.concept_id)
                .where(
                    self.topic_active,
                    self.eligible,
                    _GRAPH_CURRENT_ASSIGNMENT,
                    ItemConcept.item_table == "feed_items",
                    ItemConcept.item_id == node.id,
                    ItemConcept.facet == "topic",
                )
                .order_by(ItemConcept.concept_id)
                .limit(self.expansion)
            )
            for assignment, label in self.session.execute(statement):
                concept = _GraphNode("skos_concept", assignment.concept_id)
                yield concept, self._assignment_edge(node, concept, assignment, label)
        if "provenance" in self.types and identity and item.topic_entity_id is not None:
            group = _GraphNode("topic_entity", item.topic_entity_id, identity)
            yield group, self._membership_edge(node, group, item)
        if "has_byline" in self.types:
            statement = (
                self.observations.where(
                    GraphObservation.pointer_id == node.id,
                    GraphObservation.kind == "has_byline",
                )
                .order_by(GraphObservation.value)
                .limit(self.expansion)
            )
            for observation in self.session.scalars(statement):
                mention = _GraphNode("byline", node.id, observation.value)
                evidence = self._observation_evidence(observation)
                evidence.update(mention=observation.value, role=observation.role)
                yield mention, _graph_edge("has_byline", node, mention, evidence)

    def _link_neighbors(self, node: _GraphNode, identity: str | None):
        locator = GraphObservation.value
        pointer = GraphObservation.pointer_id
        locators = (
            select(locator)
            .where(
                pointer == node.id,
                GraphObservation.kind == "links_to",
                GraphObservation.retracted_at.is_(None),
            )
            .distinct()
            .order_by(locator)
            .limit(self.expansion)
        )
        for url in self.session.scalars(locators):
            if (target_id := self._resolve_target(url)) is not None and target_id != node.id:
                target = _GraphNode("feed_item", target_id)
                yield target, self._link_edge(node, target, url)

        if identity is not None and self._resolve_target(identity) == node.id:
            inbound = (
                select(pointer)
                .join(FeedItem, FeedItem.id == pointer)
                .where(
                    self.eligible,
                    GraphObservation.kind == "links_to",
                    locator == identity,
                    GraphObservation.retracted_at.is_(None),
                    pointer != node.id,
                )
                .distinct()
                .order_by(pointer)
                .limit(self.expansion)
            )
            for pointer_id in self.session.scalars(inbound):
                origin = _GraphNode("feed_item", pointer_id)
                yield origin, self._link_edge(origin, node, identity)

    def _resolve_target(self, url: str) -> int | None:
        pointer = GraphObservation.pointer_id
        statement = (
            select(func.min(pointer))
            .join(FeedItem, FeedItem.id == pointer)
            .where(
                self.eligible,
                GraphObservation.kind == "identity",
                GraphObservation.value == url,
                GraphObservation.retracted_at.is_(None),
            )
            .group_by(
                FeedItem.topic_entity_id, func.coalesce(FeedItem.topic_entity_id, -FeedItem.id)
            )
            .limit(2)
        )
        choices = list(self.session.scalars(statement))
        return choices[0] if len(choices) == 1 else None

    def _link_edge(self, origin: _GraphNode, target: _GraphNode, url: str) -> dict:
        rows = self.session.scalars(
            self.observations.where(
                GraphObservation.kind == "links_to",
                GraphObservation.pointer_id == origin.id,
                GraphObservation.value == url,
            ).order_by(GraphObservation.method)
        )
        return _graph_edge(
            "links_to", origin, target, *(self._observation_evidence(row) for row in rows)
        )

    @staticmethod
    def _observation_evidence(row: GraphObservation) -> dict:
        return {"pointer_id": row.pointer_id, "revision": row.revision, "method": row.method}

    @staticmethod
    def _membership_edge(pointer: _GraphNode, group: _GraphNode, item: FeedItem) -> dict:
        return _graph_edge(
            "provenance",
            pointer,
            group,
            {
                "pointer_id": item.id,
                "method": item.match_method,
                "confidence": item.match_confidence,
            },
        )

    def _group_neighbors(self, group: _GraphNode):
        statement = (
            select(FeedItem)
            .join(GraphObservation, GraphObservation.pointer_id == FeedItem.id)
            .where(
                self.eligible,
                FeedItem.topic_entity_id == group.id,
                GraphObservation.kind == "identity",
                GraphObservation.value == group.identity,
                GraphObservation.retracted_at.is_(None),
            )
            .order_by(FeedItem.id)
            .limit(self.expansion)
        )
        for item in self.session.scalars(statement):
            pointer = _GraphNode("feed_item", item.id)
            yield pointer, self._membership_edge(pointer, group, item)

    @staticmethod
    def _assignment_edge(
        pointer: _GraphNode, concept: _GraphNode, assignment: ItemConcept, label: str
    ):
        return _graph_edge(
            "about",
            pointer,
            concept,
            {
                "assignment_id": assignment.id,
                "concept": label,
                "method": assignment.method,
                "confidence": assignment.confidence,
            },
        )

    def _concept_neighbors(self, node: _GraphNode):
        edges = []
        if "about" in self.types:
            statement = (
                select(ItemConcept, SkosConcept.pref_label)
                .join(FeedItem, FeedItem.id == ItemConcept.item_id)
                .join(SkosConcept, SkosConcept.id == ItemConcept.concept_id)
                .where(
                    self.eligible,
                    self.topic_active,
                    _GRAPH_CURRENT_ASSIGNMENT,
                    ItemConcept.item_table == "feed_items",
                    ItemConcept.facet == "topic",
                    ItemConcept.concept_id == node.id,
                )
                .order_by(ItemConcept.item_id)
                .limit(self.expansion)
            )
            for assignment, label in self.session.execute(statement):
                pointer = _GraphNode("feed_item", assignment.item_id)
                edges.append((pointer, self._assignment_edge(pointer, node, assignment, label)))
        for own, other in (
            (SkosRelation.source_concept_id, SkosRelation.target_concept_id),
            (SkosRelation.target_concept_id, SkosRelation.source_concept_id),
        ):
            remaining = self.expansion - len(edges)
            if remaining == 0:
                break
            statement = (
                select(SkosRelation, other, SkosConcept.pref_label)
                .join(SkosConcept, SkosConcept.id == other)
                .where(
                    self.topic_active,
                    own == node.id,
                    SkosRelation.relation_type.in_(self.types & set(_SKOS_EDGES)),
                )
                .order_by(other, SkosRelation.relation_type)
                .limit(remaining)
            )
            for relation, other_id, label in self.session.execute(statement):
                origin = _GraphNode("skos_concept", relation.source_concept_id)
                target = _GraphNode("skos_concept", relation.target_concept_id)
                neighbor = _GraphNode("skos_concept", other_id)
                edges.append(
                    (
                        neighbor,
                        _graph_edge(
                            relation.relation_type,
                            origin,
                            target,
                            {"concept": label, "relation_id": relation.id},
                        ),
                    )
                )
        yield from edges


def _feed_item_row(item: FeedItem) -> FeedItemRow:
    return FeedItemRow(
        id=item.id,
        source=item.source,
        title=item.title,
        url=item.url,
        category=item.category,
        published_at=item.published_at,
        matched_keywords=item.matched_keywords,
        topic_entity_id=item.topic_entity_id,
    )


def _saved_view(row: FeedView) -> SavedView:
    return SavedView(id=row.id, name=row.name, is_default=row.is_default)


def _managed_keyword(row: FeedKeyword) -> ManagedKeyword:
    return ManagedKeyword(id=row.id, keyword=row.keyword, keyword_type=row.keyword_type)


def _get_view(session: Session, name: str) -> FeedView:
    view = session.scalars(select(FeedView).where(FeedView.name == name)).first()
    if view is None:
        raise UnknownViewError(f"no such view: {name!r}")
    return view


def _list_views(session: Session) -> list[FeedView]:
    return list(session.scalars(select(FeedView).order_by(FeedView.name)))


def _get_view_by_id(session: Session, view_id: int) -> FeedView:
    view = session.get(FeedView, view_id)
    if view is None:
        raise UnknownViewError("Saved view does not exist")
    return view


def _save_view_name(session: Session, view: FeedView, name: str) -> FeedView:
    name = name.strip()
    if not name:
        raise ValueError("View name is required")
    if "\x00" in name:
        raise ValueError("View name cannot contain a null character")
    view.name = name
    session.add(view)
    try:
        session.flush()
    except IntegrityError as exc:
        raise ValueError("A view with that name already exists") from exc
    return view


def _create_view(session: Session, name: str, *, category: str = "", source: str = "") -> FeedView:
    filters = {
        key: [value]
        for key, raw in (("category", category), ("source", source))
        if (value := raw.strip())
    }
    if any("\x00" in values[0] for values in filters.values()):
        raise ValueError("Category and source cannot contain null characters")
    return _save_view_name(session, FeedView(filter_json=filters), name)


def _rename_view(session: Session, view_id: int, name: str) -> FeedView:
    return _save_view_name(session, _get_view_by_id(session, view_id), name)


def _delete_view(session: Session, view_id: int) -> None:
    session.delete(_get_view_by_id(session, view_id))


def _get_item_feedback(session: Session, items: list[FeedItem]) -> ItemFeedback:
    entity_ids = {item.topic_entity_id for item in items if item.topic_entity_id is not None}
    if not entity_ids:
        return {}
    latest_rating = (
        select(FeedFeedback.rating)
        .where(FeedFeedback.topic_entity_id == TopicEntity.id)
        .order_by(FeedFeedback.id.desc())
        .limit(1)
        .scalar_subquery()
    )
    return {
        entity_id: (score, rating)
        for entity_id, score, rating in session.execute(
            select(TopicEntity.id, TopicEntity.relevance_score, latest_rating).where(
                TopicEntity.id.in_(entity_ids)
            )
        )
    }


def _filter_items(
    session: Session,
    *,
    view_name: str | None = None,
    category: str | None = None,
    source: str | None = None,
    since: datetime | None = None,
    limit: int | None = None,
    query: str | None = None,
    sort_by: str | None = None,
) -> list[FeedItem]:
    return list(
        session.scalars(
            _filtered_items_statement(
                session,
                view_name=view_name,
                category=category,
                source=source,
                since=since,
                limit=limit,
                query=query,
                sort_by=sort_by,
            )
        )
    )


def _list_keywords(session: Session) -> list[FeedKeyword]:
    return list(session.scalars(select(FeedKeyword).order_by(FeedKeyword.keyword)))


def _get_keyword(session: Session, keyword_id: int) -> FeedKeyword:
    row = session.get(FeedKeyword, keyword_id)
    if row is None:
        raise ValueError("Keyword does not exist")
    return row


def _save_keyword(
    session: Session, keyword: str, keyword_type: str, *, keyword_id: int | None = None
) -> FeedKeyword:
    keyword = keyword.strip()
    if not keyword:
        raise ValueError("Keyword is required")
    if "\x00" in keyword:
        raise ValueError("Keyword cannot contain a null character")
    if keyword_type not in {"include", "suppress"}:
        raise ValueError("Keyword type must be include or suppress")
    row = FeedKeyword() if keyword_id is None else _get_keyword(session, keyword_id)
    row.keyword = keyword
    row.keyword_type = keyword_type
    session.add(row)
    try:
        session.flush()
    except IntegrityError as exc:
        raise ValueError("That keyword already exists") from exc
    return row


def _remove_keyword(session: Session, keyword_id: int) -> None:
    session.delete(_get_keyword(session, keyword_id))


def _stored_digest(row: Digest) -> StoredDigest:
    return StoredDigest(
        row.id,
        row.period_start,
        row.period_end,
        deepcopy(row.content_json),
        row.content_markdown,
        row.model_used,
    )


def _digest_edition_statement(period_start: datetime, period_end: datetime):
    return select(DigestEdition).where(
        DigestEdition.period_start == period_start, DigestEdition.period_end == period_end
    )


def _stored_digest_edition(row: DigestEdition) -> StoredDigestEdition:
    return StoredDigestEdition(
        row.idempotency_key, RenderedDigest(row.subject, row.html, row.text), row.status
    )


def _pending_digest_edition(edition_id: str):
    return update(DigestEdition).where(
        DigestEdition.idempotency_key == edition_id, DigestEdition.status != "sent"
    )


def _eligible_for_title(threshold: float) -> tuple[ColumnElement[bool], ...]:
    return (
        TopicEntity.display_title.is_(None),
        TopicEntity.relevance_score >= threshold,
        topic_entity_not_fully_source_deleted(),
    )


def _digest_topic(
    session: Session, row: TopicEntity, *, include_topic_labels: bool = False
) -> DigestTopic:
    sources = [
        DigestSource(item.source, item.url, item.title, item.content)
        for item in session.scalars(select(FeedItem).where(FeedItem.topic_entity_id == row.id))
    ]
    return DigestTopic(
        row.id,
        row.canonical_title,
        row.canonical_url,
        row.display_title,
        row.category,
        row.source_count,
        row.embedding,
        row.updated_at,
        sources,
        _top_level_topic_label(session, row.id) if include_topic_labels else None,
    )


def _top_level_topic_label(session: Session, entity_id: int) -> str | None:
    """Return the deterministic root label for an entity's topic-facet assignment.

    A valid taxonomy has one topic path.  If an in-progress taxonomy has multiple
    broader parents, select the lowest-id root deterministically rather than making
    routing depend on database row order.  A cycle or a missing concept is treated as
    unresolved so the legacy category migration fallback remains available.
    """
    assignment = session.scalar(
        select(ItemConcept)
        .where(
            ItemConcept.item_table == "topic_entities",
            ItemConcept.item_id == entity_id,
            ItemConcept.facet == "topic",
        )
        .order_by(ItemConcept.id)
    )
    if assignment is None:
        return None

    concept = session.get(SkosConcept, assignment.concept_id)
    if concept is None:
        return None
    current_ids = {concept.id}
    visited: set[int] = set()
    root_ids: set[int] = set()
    while current_ids:
        if current_ids & visited:
            return None
        visited.update(current_ids)
        relations = session.execute(
            select(SkosRelation.source_concept_id, SkosRelation.target_concept_id).where(
                SkosRelation.source_concept_id.in_(current_ids),
                SkosRelation.relation_type == "broader",
            )
        ).all()
        children_with_parents = {source_id for source_id, _ in relations}
        root_ids.update(current_ids - children_with_parents)
        parent_ids = {target_id for _, target_id in relations}
        current_ids = parent_ids
    if not root_ids:
        return None
    root = session.get(SkosConcept, min(root_ids))
    return root.pref_label if root is not None else None


def _load_or_seed_profile(session: Session) -> InterestProfile:
    rows = list(session.scalars(select(InterestProfileRow)))
    if len(rows) > 1:
        raise RuntimeError("interest_profiles must contain exactly one row")
    if rows:
        row = rows[0]
        return InterestProfile(decode_embedding(row.centroid), alpha=row.alpha)

    vectors = [
        vector
        for blob in session.scalars(
            select(FeedItem.embedding).where(
                FeedItem.source == "bookmarks", FeedItem.embedding.is_not(None)
            )
        )
        if (vector := decode_embedding(blob)) is not None
    ]
    profile = InterestProfile.seed_from(vectors)
    session.add(
        InterestProfileRow(centroid=encode_embedding(profile.centroid), alpha=profile.alpha)
    )
    return profile


def project_mining_topic(entity: TopicEntity) -> MiningTopic:
    return MiningTopic(
        id=entity.id,
        canonical_title=entity.canonical_title,
        canonical_url=entity.canonical_url,
        stable_id_kind=entity.stable_id_kind,
        stable_id_value=entity.stable_id_value,
        category=entity.category,
        rank_position=entity.rank_position,
        relevance_score=entity.relevance_score,
        is_exploration=entity.is_exploration,
        updated_at=entity.updated_at,
    )


class SqlAlchemyBacklogMiningOperations:
    def __init__(self, session: Session) -> None:
        from rumen.backlog_mining.repository import CandidateRepository

        self._session = session
        self._repository = CandidateRepository(session)
        self._topics: dict[int, TopicEntity] = {}
        self._mapping_review: BacklogMappingReview | None = None

    def start_run(self, config_snapshot: dict[str, Any]) -> int:
        run = BacklogMiningRun(status="running", config_snapshot=config_snapshot, counts={})
        self._session.add(run)
        self._session.commit()
        return run.id

    def complete_run(self, run_id: int, counts: dict[str, int], completed_at: datetime) -> None:
        run = self._session.get_one(BacklogMiningRun, run_id)
        run.status = "completed"
        run.counts = counts
        run.completed_at = completed_at
        self._session.commit()

    def fail_run(
        self, run_id: int, counts: dict[str, int], error: dict[str, str], completed_at: datetime
    ) -> None:
        self._session.rollback()
        run = self._session.get(BacklogMiningRun, run_id)
        if run is not None:
            run.status = "failed"
            run.counts = counts
            run.error_payload = error
            run.completed_at = completed_at
            self._session.commit()

    def ranked_topic_ids(self) -> list[int]:
        self._topics = {
            entity.id: entity
            for entity in self._session.scalars(
                select(TopicEntity)
                .where(TopicEntity.rank_position.is_not(None))
                .order_by(TopicEntity.rank_position, TopicEntity.id)
            )
        }
        return list(self._topics)

    def topic(self, entity_id: int) -> MiningTopic:
        return project_mining_topic(self._topics[entity_id])

    def sources(self, entity_id: int) -> list[MiningSource]:
        return [
            MiningSource(item.id, item.url, item.content, item.published_at)
            for item in self._session.scalars(
                select(FeedItem).where(FeedItem.topic_entity_id == entity_id).order_by(FeedItem.id)
            )
        ]

    def current_digest(
        self, entity_id: int, *, period_start: datetime, period_end: datetime
    ) -> MiningDigest | None:
        digest = self._session.scalar(
            select(Digest)
            .join(DigestEntity, DigestEntity.digest_id == Digest.id)
            .where(
                DigestEntity.topic_entity_id == entity_id,
                Digest.period_start >= period_start,
                Digest.period_end <= period_end,
            )
            .order_by(Digest.period_end.desc(), Digest.id.desc())
        )
        return {"id": digest.id, "excerpt": digest.content_markdown[:1000]} if digest else None

    def routing_history(self, revision: str) -> tuple[set[str | None], dict[int, set[str]]]:
        notified = set(
            self._session.scalars(
                select(BacklogMappingReview.category)
                .where(
                    BacklogMappingReview.notification_status == "sent",
                    BacklogMappingReview.decision_inputs["route_revision"].as_string() == revision,
                )
                .distinct()
            )
        )
        linked: dict[int, set[str]] = {}
        for entity, target in self._session.execute(
            select(BacklogCandidate.topic_entity_id, BacklogCandidate.target_identity)
            .join(
                BacklogCandidateTaskLink,
                BacklogCandidateTaskLink.origin_candidate_id == BacklogCandidate.id,
            )
            .distinct()
        ):
            if entity is not None and target is not None:
                linked.setdefault(entity, set()).add(target)
        return notified, linked

    def stage_mapping_review(self, **review: Unpack[MappingReviewInput]) -> None:
        self._mapping_review = BacklogMappingReview(**review)
        self._session.add(self._mapping_review)
        self._session.flush()

    def publish_mapping_review(self, notification: tuple[str, str | None] | None) -> None:
        review = self._mapping_review
        assert review is not None
        if notification is not None:
            review.notification_status, review.notification_error = notification
        self._session.commit()
        self._mapping_review = None

    def create_draft(self, **draft: Unpack[MiningCandidateInput]) -> tuple[MiningCandidate, bool]:
        existing = self._repository._active_candidate(draft["fingerprint"])
        candidate = self._repository.create_candidate(**draft)
        return MiningCandidate(candidate.id, candidate.content_snapshot), existing is not None

    def record_incomplete_draft(self, candidate_id: int, missing: list[str]) -> None:
        candidate = self._repository._candidate(candidate_id)
        candidate.assessment = {
            **candidate.assessment,
            "incomplete_draft": {"missing_or_invalid_fields": missing},
        }

    def has_candidate_evidence_links(self, candidate_id: int) -> bool:
        from rumen.backlog_mining.review import _evidence_links

        return any(
            link.strip()
            for link in _evidence_links(self._session, self._repository._candidate(candidate_id))
        )

    def resume_automatic_promotions(self) -> None:
        attempts = self._session.scalars(
            select(BacklogCandidatePromotion).where(
                BacklogCandidatePromotion.state.in_(("pending", "failed"))
            )
        ).all()
        for attempt in attempts:
            if attempt.requested_payload.get("automatic_held") is True:
                self.promote_automatic(attempt.candidate_id)

    def promote_automatic(self, candidate_id: int) -> None:
        from rumen.backlog_mining.promotion import PromotionExecutor, PromotionRequest
        from rumen.backlog_mining.repository import CandidateNotFoundError

        try:
            PromotionExecutor(SqlAlchemyCurationStore(self._session)).promote(
                candidate_id,
                PromotionRequest(
                    primitive="new",
                    actor="rumen-backlog-mining",
                    operation_id=f"automatic-held:{candidate_id}",
                    automatic_held=True,
                ),
            )
        except CandidateNotFoundError as exc:
            raise ValueError("automatic promotion candidate no longer exists") from exc

    def record_discovered_match(
        self,
        run_id: int,
        item: TaskInventoryItem,
        checked_at: datetime | None,
        *,
        is_closed: bool,
        **draft: Unpack[MiningCandidateInput],
    ) -> None:
        candidate = self._session.scalar(
            select(BacklogCandidate)
            .where(BacklogCandidate.fingerprint == draft["fingerprint"])
            .order_by(BacklogCandidate.id)
        )
        if candidate is None:
            candidate = self._repository.create_candidate(**draft)
            if not is_closed:
                candidate.state = "knowledge_only"
        self._session.add(
            BacklogTaskMatch(
                candidate_id=candidate.id,
                mining_run_id=run_id,
                task_store=item.task_store,
                external_task_key=item.external_task_key,
                title=item.title,
                state=item.state,
                closure_reason_text=item.closure_reason_text,
                match_evidence={
                    "match_method": "canonical_title_exact",
                    "inventory_checked_at": str(checked_at),
                },
            )
        )

    def trusted_category(self, entity_id: int, category: str | None) -> bool:
        """Only human/rule-owned taxonomy decisions may create a new routing entry."""
        if category is None:
            return False
        human_entity_category = self._session.scalar(
            select(ItemConcept.id)
            .join(SkosConcept, SkosConcept.id == ItemConcept.concept_id)
            .where(
                ItemConcept.item_table == "topic_entities",
                ItemConcept.item_id == entity_id,
                ItemConcept.facet == "topic",
                ItemConcept.method.startswith("human:"),
                SkosConcept.pref_label == category,
            )
            .limit(1)
        )
        if human_entity_category is not None:
            return True
        return (
            self._session.scalar(
                select(FeedItem.id)
                .where(
                    FeedItem.topic_entity_id == entity_id,
                    FeedItem.category == category,
                    or_(
                        FeedItem.classification_method == "rule",
                        FeedItem.classification_method.startswith("human:"),
                    ),
                )
                .limit(1)
            )
            is not None
        )

    def observe_candidate_family(
        self,
        entity_id: int,
        target_identity: str,
        inventory: TaskInventory,
        run_id: int,
        evidence: list[dict[str, Any]],
        *,
        check_incomplete: bool,
    ) -> tuple[MiningFamilyDisposition | None, bool]:
        family = self._repository.find_by_family_key(
            topic_entity_id=entity_id, target_identity=target_identity
        )
        observed = {(item.task_store, item.external_task_key): item for item in inventory.items}
        for candidate in family:
            links = list(
                self._session.scalars(
                    select(BacklogCandidateTaskLink).where(
                        BacklogCandidateTaskLink.fingerprint == candidate.fingerprint
                    )
                )
            )
            for link in links:
                item = observed.get((link.task_store, link.external_task_key))
                if item is not None and item.state.casefold() in {
                    "closed",
                    "done",
                    "resolved",
                    "archived",
                }:
                    link.last_observed_title = item.title
                    link.last_observed_state = item.state
                    link.last_observed_closure_reason = item.closure_reason_text
                    link.checked_at = datetime.now(UTC)
                    self._record_match_observation(
                        candidate.id, item, run_id, evidence, {"task_link_id": link.id}
                    )
                    return "closed_review", False
            if links:
                self._repository.append_evidence(candidate.id, evidence)
                return "linked", False
            match = self._session.scalar(
                select(BacklogTaskMatch)
                .where(BacklogTaskMatch.candidate_id == candidate.id)
                .order_by(BacklogTaskMatch.id.desc())
            )
            if match is None:
                continue
            item = observed.get((match.task_store, match.external_task_key))
            if item is None:
                self._repository.append_evidence(candidate.id, evidence)
                return "missing_from_complete_inventory", False
            self._record_match_observation(
                candidate.id, item, run_id, evidence, {"prior_match_id": match.id}
            )
            if item.state.casefold() in {"closed", "done", "resolved", "archived"}:
                return "closed_review", False
            return "open_unlinked", False
        return None, check_incomplete and any(
            candidate.state == "draft" and candidate.assessment.get("incomplete_draft")
            for candidate in family
        )

    def _record_match_observation(
        self,
        candidate_id: int,
        item: TaskInventoryItem,
        run_id: int,
        evidence: list[dict[str, Any]],
        match_reference: dict[str, int],
    ) -> None:
        self._session.add(
            BacklogTaskMatch(
                candidate_id=candidate_id,
                mining_run_id=run_id,
                task_store=item.task_store,
                external_task_key=item.external_task_key,
                title=item.title,
                state=item.state,
                closure_reason_text=item.closure_reason_text,
                match_evidence={
                    **match_reference,
                    "inventory_checked_at": str(item.updated_at),
                },
            )
        )
        evidence = [
            *evidence,
            {
                "kind": "task_inventory_match",
                "excerpt": item.title,
                "metadata": {
                    "task_store": item.task_store,
                    "external_task_key": item.external_task_key,
                    "state": item.state,
                    "closure_reason_text": item.closure_reason_text,
                },
            },
        ]
        self._repository.append_evidence(candidate_id, evidence)


class SqlAlchemyRankingOperations:
    def __init__(self, session: Session) -> None:
        self._session = session
        self._entities: dict[int, TopicEntity] = {}

    def ranking_inputs(
        self, half_lives: dict[str, float], default_half_life_days: float
    ) -> list[RankInput]:
        session = self._session
        self._entities = {
            entity.id: entity
            for entity in session.scalars(
                select(TopicEntity).where(topic_entity_not_fully_source_deleted())
            )
        }
        inputs = [
            RankInput(
                entity_id=entity.id,
                embedding=decode_embedding(entity.embedding),
                timestamp=entity.earliest_seen,
                half_life_days=half_lives.get(entity.category or "", default_half_life_days),
            )
            for entity in self._entities.values()
        ]
        session.commit()
        return inputs

    def save_rankings(self, ranked: list[RankedEntity], *, commit_batch_size: int) -> None:
        session = self._session
        for index, result in enumerate(ranked, start=1):
            entity = self._entities[result.entity_id]
            entity.relevance_score = result.score
            entity.rank_position = result.rank
            entity.is_exploration = int(result.is_exploration)
            if index % commit_batch_size == 0:
                session.commit()
        session.commit()


def _apply_detail(item: FeedItem, detail: dict, now: datetime) -> bool:
    snippet, content, status = detail["snippet"], detail["contentDetails"], detail["status"]
    title = snippet.get("title")
    if not isinstance(title, str) or not title:
        raise ValueError("malformed title")
    description = snippet.get("description")
    if description is not None and not isinstance(description, str):
        raise ValueError("malformed description")
    metadata = dict(item.link_metadata or {})
    metadata.update(
        {
            "duration": content.get("duration")
            if isinstance(content.get("duration"), str)
            else None,
            "channel_id": snippet.get("channelId")
            if isinstance(snippet.get("channelId"), str)
            else None,
            "caption_available": status.get("caption") == "true",
            "availability": "available",
            "youtube_api_refreshed_at": now.astimezone(UTC).isoformat(),
        }
    )
    if isinstance(snippet.get("publishedAt"), str):
        metadata["video_published_at"] = snippet["publishedAt"]
    changed = item.title != title or item.content != description
    item.title, item.content = title, description
    item.author = (
        snippet.get("channelTitle") if isinstance(snippet.get("channelTitle"), str) else None
    )
    item.link_metadata = metadata
    return changed


def _metadata_is_expired(state: YouTubeVideoState, now: datetime) -> bool:
    return (
        state.metadata_refreshed_at is not None
        and state.metadata_refreshed_at <= now - timedelta(days=30)
    )


def _clear_expired_provider_fields(
    session: Session, item: FeedItem, state: YouTubeVideoState
) -> None:
    """Retain only durable Rumen curation facts after the API-data retention window."""
    item.title = f"YouTube video {state.video_id}"
    item.content = None
    item.author = None
    item.link_metadata = {
        "playlist_id": state.playlist_id,
        "availability": "unavailable",
    }
    requeue_source_refresh(session, item)


def _set_item_projection(row: FeedItem, item: RawItem) -> None:
    """Update mutable source fields without replacing the pointer/audit row."""
    row.url, row.title, row.content, row.author = item.url, item.title, item.content, item.author
    row.published_at = item.published_at
    row.category, row.categories, row.domains = item.category, item.categories, item.domains
    row.link_metadata = item.metadata or None
    row.embedding = None
    row.classification_confidence = None
    row.classification_method = None
    row.facets_classified_at = None


def _training_methods(seed_existing: bool) -> ColumnElement[bool]:
    from rumen.taxonomy.hmc.fit import SEED_METHODS

    methods = ItemConcept.method.startswith("bootstrap:")
    if seed_existing:
        methods = methods | ItemConcept.method.in_(tuple(SEED_METHODS))
    return methods


def _training_item_text(session: Session, item_table: str, item_id: int) -> str:
    if item_table == "feed_items":
        item = session.get(FeedItem, item_id)
        return f"{item.title or ''}\n{item.content or ''}".strip() if item is not None else ""
    if item_table == "topic_entities":
        entity = session.get(TopicEntity, item_id)
        return entity.canonical_title.strip() if entity is not None else ""
    return ""


def project_item(item: FeedItem) -> ClassificationItem:
    return ClassificationItem(
        item.id, item.source, item.url, item.stable_id_kind, item.title, item.content, item.category
    )


def _has_human_facet(session: Session, item_id: int, facet: str) -> bool:
    return (
        session.scalar(
            select(ItemConcept.id)
            .where(
                ItemConcept.item_table == "feed_items",
                ItemConcept.item_id == item_id,
                ItemConcept.facet == facet,
                ItemConcept.method.startswith("human:"),
            )
            .limit(1)
        )
        is not None
    )


def replace_facet(session: Session, item: FeedItem, assignment: FacetAssignment) -> None:
    if assignment.method.startswith(("bootstrap:", "human:")):
        raise ClassificationError("live HMC method must not use bootstrap: or human: provenance")
    if assignment.method not in {"rule", "hmc", "llm"}:
        raise ClassificationError(f"invalid live classification method {assignment.method!r}")
    if _has_human_facet(session, item.id, assignment.facet):
        return
    session.execute(
        delete(ItemConcept).where(
            ItemConcept.item_table == "feed_items",
            ItemConcept.item_id == item.id,
            ItemConcept.facet == assignment.facet,
            ~ItemConcept.method.startswith("human:"),
        )
    )
    session.add_all(
        ItemConcept(
            item_table="feed_items",
            item_id=item.id,
            concept_id=concept_id,
            facet=assignment.facet,
            confidence=confidence,
            method=assignment.method,
        )
        for concept_id, confidence in assignment.concept_confidences.items()
    )


class SqlAlchemyClassificationOperations:
    def __init__(self, session: Session, snapshot: ClassifierMetricSnapshot | None = None) -> None:
        self._session = session
        self._snapshot = snapshot
        self._snapshot_id: int | None = None
        self._items: dict[int, FeedItem] = {}

    def active_concepts(self) -> dict[str, list[ClassificationConcept]]:
        result: dict[str, list[ClassificationConcept]] = {}
        for concept in self._session.scalars(
            select(SkosConcept).where(SkosConcept.status == "active")
        ):
            result.setdefault(concept.facet, []).append(
                ClassificationConcept(concept.id, concept.facet, concept.pref_label, concept.status)
            )
        return result

    def classification_parents(self, concept_ids: set[int]) -> dict[int, set[int]]:
        result: dict[int, set[int]] = {}
        if not concept_ids:
            return result
        for relation in self._session.scalars(
            select(SkosRelation).where(SkosRelation.relation_type.in_(("broader", "narrower")))
        ):
            child, parent = (
                (relation.source_concept_id, relation.target_concept_id)
                if relation.relation_type == "broader"
                else (relation.target_concept_id, relation.source_concept_id)
            )
            if child in concept_ids:
                result.setdefault(child, set()).add(parent if parent in concept_ids else -1)
        return result

    def has_human_facet(self, item_id: int, facet: str) -> bool:
        return _has_human_facet(self._session, item_id, facet)

    def legacy_start_classification_pass(
        self,
        *,
        report_metadata: dict[str, dict | None],
        tau_class: float,
        classifier_path: str | None,
    ) -> ClassifierMetricSnapshot:
        return metrics._start_or_resume_pass(
            self._session,
            report_metadata=report_metadata,
            tau_class=tau_class,
            classifier_path=classifier_path,
        )

    def start_classification_pass(
        self,
        *,
        report_metadata: dict[str, dict | None],
        tau_class: float,
        classifier_path: str | None,
    ) -> str:
        snapshot = self.legacy_start_classification_pass(
            report_metadata=report_metadata, tau_class=tau_class, classifier_path=classifier_path
        )
        self._snapshot = snapshot
        self._snapshot_id = snapshot.id
        pass_id = snapshot.classification_pass_id
        self._session.commit()
        return pass_id

    def legacy_finalize_classification_pass(self, snapshot: ClassifierMetricSnapshot) -> None:
        metrics._finalize_pass(self._session, snapshot)

    def complete_classification_pass(self) -> None:
        assert self._snapshot is not None
        self.legacy_finalize_classification_pass(self._snapshot)
        self._session.commit()

    def classification_alarms(self, threshold: float) -> list[dict]:
        assert self._snapshot is not None
        return metrics.snapshot_payload(self._snapshot, threshold=threshold)["alarms"]

    def legacy_fail_classification_pass(
        self, snapshot: ClassifierMetricSnapshot, error_message: str
    ) -> None:
        snapshot.error_message = error_message
        self._session.add(snapshot)
        self._session.commit()

    def fail_classification_pass(self, error_message: str) -> None:
        self._session.rollback()
        snapshot = self._session.get(ClassifierMetricSnapshot, self._snapshot_id)
        if snapshot is not None:
            self.legacy_fail_classification_pass(snapshot, error_message)

    def pending_classification_ids(self) -> list[int]:
        eligibility = [FeedItem.status == "active", FeedItem.facets_classified_at.is_(None)]
        if self._snapshot is not None:
            eligibility.extend(
                (
                    FeedItem.id > self._snapshot.processed_item_cursor,
                    FeedItem.id <= self._snapshot.eligibility_high_water_id,
                )
            )
        self._items = {
            item.id: item
            for item in self._session.scalars(
                select(FeedItem).where(*eligibility).order_by(FeedItem.id)
            )
        }
        return list(self._items)

    @contextmanager
    def batched_classification(self) -> Iterator[None]:
        with batched_write_mode(self._session):
            yield

    @contextmanager
    def classification_row_attempt(self) -> Iterator[None]:
        with self._session.begin_nested():
            yield

    def classification_item(self, item_id: int) -> ClassificationItem:
        return project_item(self._items[item_id])

    def apply_classification(
        self, item: ClassificationItem, result: ClassificationResult, *, drop: bool
    ) -> tuple[str | None, bool]:
        session = self._session
        row = self._items[item.id]
        source_category = item.category not in (None, "unclassified")
        session.execute(
            delete(ItemConcept).where(
                ItemConcept.item_table == "feed_items",
                ItemConcept.item_id == row.id,
                ~ItemConcept.method.startswith("human:"),
            )
        )
        for assignment in result.assignments:
            cascade._replace_facet(session, row, assignment)
        method = None
        dropped = False
        if source_category:
            row.classification_confidence, row.classification_method = None, "source"
        elif result.category is None:
            row.category, row.classification_confidence, row.classification_method = (
                "unclassified",
                None,
                None,
            )
            method = "unclassified"
        else:
            row.category, row.classification_confidence, row.classification_method = (
                result.category,
                result.confidence,
                result.method,
            )
            method = result.method
            if drop:
                log_drop(
                    session,
                    source=row.source,
                    source_id=row.source_id,
                    url=row.url,
                    title=row.title,
                    reason="classified_out_of_scope",
                    drop_confidence=result.confidence or 0.0,
                )
                row.status = "dropped"
                dropped = True
        if not any(decision.tier2_budget_refused for decision in result.decisions):
            row.facets_classified_at = datetime.now(UTC)
        session.flush()
        return method, dropped

    def commit_classification_batch(
        self, decisions: list[FacetDecision], *, cursor: int | None
    ) -> None:
        if self._snapshot is not None and cursor is not None:
            metrics.accumulate_decisions(self._snapshot, decisions, cursor=cursor)
            self._session.flush()
        self._session.commit()

    def rollback_classification_batch(self) -> None:
        self._session.rollback()


class SqlAlchemyKeywordFilterOperations:
    def __init__(self, session: Session, scope: ExitStack) -> None:
        self._session = session
        self._inclusion = self._keywords("include")
        self._suppress = self._keywords("suppress")
        scope.enter_context(batched_write_mode(session))
        self._items = enumerate(
            session.scalars(select(FeedItem).where(FeedItem.status != "dropped")).all(), start=1
        )

    def _keywords(self, keyword_type: str) -> list[str]:
        return list(
            self._session.scalars(
                select(FeedKeyword.keyword).where(FeedKeyword.keyword_type == keyword_type)
            )
        )

    def apply_keyword_batch(
        self,
        *,
        open_when_empty: bool,
        bypass_sources: frozenset[str],
        commit_batch_size: int,
    ) -> tuple[dict[str, int], bool]:
        session = self._session
        counts = {"kept": 0, "dropped_keyword_miss": 0, "dropped_suppressed": 0}
        for index, item in self._items:
            matches, reason = evaluate_keyword_rules(
                f"{item.title or ''} {item.content or ''}",
                self._inclusion,
                self._suppress,
                require_match=(
                    not bypasses_inclusion(item.source, bypass_sources)
                    and (bool(self._inclusion) or not open_when_empty)
                ),
            )
            item.matched_keywords = matches or None
            if reason is None:
                counts["kept"] += 1
            else:
                log_drop(
                    session,
                    source=item.source,
                    source_id=item.source_id,
                    url=item.url,
                    title=item.title,
                    reason=reason,
                    drop_confidence=1.0,
                )
                item.status = "dropped"
                counts[f"dropped_{reason}"] += 1
            if index % commit_batch_size == 0:
                session.commit()
                return counts, False
        session.commit()
        return counts, True


def preflight_storage(config: PipelineConfig) -> None:
    """Reject unavailable storage selections before a caller opens a store."""
    if config.storage.backend != "sqlalchemy":
        raise ValueError("storage.backend must be 'sqlalchemy'")


def resolve_database_dsn(config: PipelineConfig) -> str | None:
    """Resolve the documented DSN precedence: environment, then config, then error later."""
    return os.environ.get("RUMEN_DB_DSN") or config.database.dsn


def open_store(config: PipelineConfig) -> CurationStore:
    """Preflight and open the configured curation store.

    ``RUMEN_DB_DSN`` wins over ``database.dsn``.  The engine itself retains the
    explicit-DSN error when neither source is configured.
    """
    preflight_storage(config)
    if not os.environ.get("RUMEN_DB_DSN") and config.database.dsn is not None:
        os.environ["RUMEN_DB_DSN"] = config.database.dsn
    return SqlAlchemyCurationStore(get_engine())


def open_storage(config: PipelineConfig) -> Engine:
    """Open the configured engine for callers of the legacy API."""
    store = open_store(config)
    if not isinstance(store, SqlAlchemyCurationStore):
        raise ValueError("the configured storage does not expose a SQLAlchemy engine")
    return store.engine

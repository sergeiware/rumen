"""Schedulable entrypoints — the full pipeline chain + the period digest (T-10, AD-2).

Scheduler-agnostic orchestration with exit-code and idempotency semantics.
Configure scheduling outside this package to suit your sources and digest needs.
"""

from __future__ import annotations

import logging
import time
import traceback
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Generic, TypeVar, cast

from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from rumen.adapters.base import ChangeSourceAdapter, SourceAdapter
from rumen.adapters.youtube import YouTubePlaylistAdapter
from rumen.backlog_mining.judge import ActionabilityJudge
from rumen.backlog_mining.notifications import NotificationChannel
from rumen.backlog_mining.task_store import TaskStoreReader
from rumen.classifier.cascade import classify_pending_items
from rumen.classifier.metrics import classification_report_metadata
from rumen.classifier.tier1_embedding import DEFAULT_TAU_CLASS
from rumen.config import PipelineConfig
from rumen.digest import (
    polish_digest_with_store,
    resolve_display_title,
    synthesize_extractive_with_store,
    synthesize_with_store,
)
from rumen.grouping import group_pending
from rumen.grouping.embedding_residue import DEFAULT_TAU_HIGH, DEFAULT_TAU_LOW
from rumen.ingest import FAILURE_CLASS_TRANSIENT, ingest_changes, ingest_source
from rumen.keyword_filter import filter_keywords
from rumen.llm import BudgetedLlmCommand, LlmCommand
from rumen.models import (
    Digest,
    FeedRun,
)
from rumen.ranking.interest_profile import InterestProfile
from rumen.ranking.rank import (
    DEFAULT_EXPLORATION,
    DEFAULT_LAMBDA,
    rank_stored_topics,
)
from rumen.ranking.rank import (
    MEDIUM_HALF_LIFE as DEFAULT_HALF_LIFE,
)
from rumen.source_maintenance import MaintenanceOperations, SourceMaintainer, StoreSourceMaintainer
from rumen.storage import SqlAlchemyCurationStore

if TYPE_CHECKING:
    from rumen.backlog_mining.service import MiningResult
    from rumen.storage import CurationStore, IngestRun, StoredDigest
    from rumen.taxonomy.audit import TaxonomyAuditResult
    from rumen.taxonomy.hmc.fit import FacetFitReport

logger = logging.getLogger(__name__)

EX_TEMPFAIL = 75
RunRow = TypeVar("RunRow")


@contextmanager
def _phase(name: str):
    """Log a pipeline phase's start + duration so a stall is attributable in real time
    (the run is otherwise a black box between progress samples). INFO-level; the CLI wires
    logging to stderr."""
    logger.info("phase %s: start", name)
    start = time.perf_counter()
    try:
        yield
    finally:
        logger.info("phase %s: done in %.1fs", name, time.perf_counter() - start)


def _utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass(slots=True)
class PipelineResult(Generic[RunRow]):
    ingest_runs: list[RunRow] = field(default_factory=list)
    classified: dict = field(default_factory=dict)
    filtered: dict = field(default_factory=dict)
    grouped: dict = field(default_factory=dict)
    ranked_count: int = 0
    llm_calls: int = 0
    llm_failures: int = 0
    llm_budget_tripped: bool = False
    classification_pass_id: str | None = None
    classifier_alarms: list[dict] = field(default_factory=list)
    youtube: dict[str, dict] = field(default_factory=dict)
    ok: bool = True
    transient_failures: int = 0
    permanent_failures: int = 0
    failed_sources: list[str] = field(default_factory=list)

    def fail(self, *, transient: bool = False) -> None:
        """Record one failure: ``transient`` ones are worth a scheduler redelivery."""
        self.ok = False
        if transient:
            self.transient_failures += 1
        else:
            self.permanent_failures += 1

    @property
    def exit_code(self) -> int:
        """0 on success, 75 when every failure is transient, else 1 (never redelivered)."""
        if self.ok:
            return 0
        if self.transient_failures and not self.permanent_failures:
            return EX_TEMPFAIL
        return 1


@dataclass(slots=True)
class BacklogMiningJobResult:
    result: MiningResult | None = None
    error: BaseException | None = None
    alert_status: str | None = None


@dataclass(slots=True)
class BacklogRefreshResult:
    pipeline: PipelineResult[FeedRun] | PipelineResult[IngestRun]
    digest: Digest | StoredDigest | None
    mining: BacklogMiningJobResult


def _record_mining_alert(
    session: Session | CurationStore,
    error: BaseException,
    *,
    run_id: int | None,
    channel: NotificationChannel | None,
    channel_setup_error: BaseException | None,
) -> str:
    """Persist a contained operational alert outcome; never re-raise delivery errors."""
    if channel_setup_error is not None:
        status = "alert_error"
        alert_error = channel_setup_error
    elif channel is None:
        status = "not_configured"
        alert_error = None
    else:
        try:
            status = (
                "sent"
                if channel.send("Rumen backlog mining failed", type(error).__name__)
                else "delivery_failed"
            )
            alert_error = None
        except Exception as exc:
            status = "alert_error"
            alert_error = exc
    store = SqlAlchemyCurationStore(session) if isinstance(session, Session) else session
    store.record_mining_alert(
        run_id,
        {
            "alert_status": status,
            "channel_setup_error": repr(channel_setup_error) if channel_setup_error else None,
            "alert_error": repr(alert_error) if alert_error else None,
        },
    )
    return status


def run_backlog_mining(
    session: Session | CurationStore,
    *,
    config: PipelineConfig,
    judge: ActionabilityJudge | None = None,
    channel: NotificationChannel | None = None,
    channel_setup_error: BaseException | None = None,
    task_store_reader: TaskStoreReader | None = None,
    digest_period_days: int = 7,
    now: datetime | None = None,
) -> BacklogMiningJobResult:
    """Run standalone mining and contain its operational alert boundary."""
    from rumen.backlog_mining.service import BacklogMiningService

    try:
        result = BacklogMiningService(
            session, config, judge, task_store_reader=task_store_reader, channel=channel
        ).mine(now=now, digest_period_days=digest_period_days)
        return BacklogMiningJobResult(result=result)
    except Exception as exc:
        run_id = getattr(exc, "run_id", None)
        return BacklogMiningJobResult(
            error=exc,
            alert_status=_record_mining_alert(
                session,
                exc,
                run_id=run_id,
                channel=channel,
                channel_setup_error=channel_setup_error,
            ),
        )


def run_backlog_refresh(
    session: Session | CurationStore,
    *,
    config: PipelineConfig,
    digest_enabled: bool = False,
    judge: ActionabilityJudge | None = None,
    channel: NotificationChannel | None = None,
    channel_setup_error: BaseException | None = None,
    task_store_reader: TaskStoreReader | None = None,
    digest_period_days: int = 7,
    local_polish: bool = False,
    local_model_id: str | None = None,
    now: datetime | None = None,
    **pipeline_kwargs,
) -> BacklogRefreshResult:
    """The one combined route: pipeline, optional digest, then mining exactly once."""
    from rumen.storage import preflight_storage

    preflight_storage(config)
    pipeline_kwargs.setdefault("adapters", config.adapters)
    pipeline_kwargs.setdefault("source_maintainers", config.source_maintainers)
    pipeline_kwargs.setdefault("llm_command", config.llm_command)
    pipeline: PipelineResult[FeedRun] | PipelineResult[IngestRun]
    if isinstance(session, Session):
        pipeline = run_pipeline(session, now=now, **pipeline_kwargs)
        store = SqlAlchemyCurationStore(session)
    else:
        pipeline = run_pipeline_with_store(session, now=now, **pipeline_kwargs)
        store = session
    digest: Digest | StoredDigest | None = None
    if digest_enabled:
        end = now or _utcnow()
        digest_kwargs = dict(
            llm_command=config.llm_command,
            period_start=end - timedelta(days=digest_period_days),
            period_end=end,
            top_n=config.digest_top_n,
            section_map=config.digest_section_map,
            local_polish=local_polish,
            local_model_id=local_model_id,
        )
        if isinstance(session, Session):
            digest = run_digest(session, **digest_kwargs)
        else:
            digest = run_digest_with_store(store, **digest_kwargs)
    mining = run_backlog_mining(
        store,
        config=config,
        judge=judge,
        channel=channel,
        channel_setup_error=channel_setup_error,
        task_store_reader=task_store_reader,
        digest_period_days=digest_period_days,
        now=now,
    )
    return BacklogRefreshResult(pipeline=pipeline, digest=digest, mining=mining)


@dataclass(frozen=True, slots=True)
class _LegacySourceMaintainer:
    maintainer: SourceMaintainer
    session: Session

    def source_name(self) -> str:
        return self.maintainer.source_name()

    def maintain_source(self, store: MaintenanceOperations) -> str:
        return self.maintainer.maintain(self.session).status


def run_pipeline(
    session: Session,
    *,
    adapters: Sequence[SourceAdapter | ChangeSourceAdapter],
    source_maintainers: Sequence[SourceMaintainer | StoreSourceMaintainer] | None = None,
    **pipeline_kwargs,
) -> PipelineResult[FeedRun]:
    store = SqlAlchemyCurationStore(session, retain_ingest_runs=True)
    maintainers = [
        maintainer
        if isinstance(maintainer, StoreSourceMaintainer)
        else _LegacySourceMaintainer(maintainer, session)
        for maintainer in source_maintainers or []
    ]
    result = run_pipeline_with_store(
        store, adapters=adapters, source_maintainers=maintainers, **pipeline_kwargs
    )
    rows = [store.legacy_ingest_run(run.id) for run in result.ingest_runs]
    return cast("PipelineResult[FeedRun]", replace(result, ingest_runs=rows))


def run_pipeline_with_store(
    storage: CurationStore,
    *,
    adapters: Sequence[SourceAdapter | ChangeSourceAdapter],
    source_maintainers: Sequence[StoreSourceMaintainer] | None = None,
    reports: dict[str, FacetFitReport] | None = None,
    llm_command: LlmCommand | None = None,
    profile: InterestProfile | None = None,
    now: datetime | None = None,
    tau_class: float = DEFAULT_TAU_CLASS,
    tau_high: float = DEFAULT_TAU_HIGH,
    tau_low: float = DEFAULT_TAU_LOW,
    mmr_lambda: float = DEFAULT_LAMBDA,
    exploration_fraction: float = DEFAULT_EXPLORATION,
    half_life_days: dict[str, float] | None = None,
    default_half_life_days: float = DEFAULT_HALF_LIFE,
    out_of_scope: frozenset[str] = frozenset(),
    max_llm_calls: int = 200,
    commit_batch_size: int = 500,
    classify_write_max_attempts: int = 3,
    classify_write_retry_backoff_seconds: float = 1.0,
    resolve_redirect: Callable[[str], str] | None = None,
    residue_window_days: int = 30,
    classifier_path: str | None = None,
    classifier_escalation_alarm_threshold: float | None = None,
    transcript_provider=None,
) -> PipelineResult[IngestRun]:
    """Run sync → classify → keyword-filter → group → rank. Idempotent (T-03/T-04 dedup).

    A failed adapter records a ``failed`` feed_run and leaves its last completed cursor in
    place. Ingest failures only fail the pipeline if every ingest attempt failed. All
    tuning thresholds (tau_*, MMR, exploration, half-lives) are caller-supplied.
    """
    now = now or _utcnow()
    result: PipelineResult[IngestRun] = PipelineResult()
    if profile is None:
        profile = storage.load_or_seed_profile()

    maintainers = {maintainer.source_name(): maintainer for maintainer in source_maintainers or []}
    with (
        _phase("ingest"),
        storage.ingestion() as ingest_store,
        storage.maintenance() as maintenance_store,
    ):
        for adapter in adapters:
            maintainer = maintainers.get(adapter.source_name())
            if maintainer is not None:
                with _phase(f"maintain:{adapter.source_name()}"):
                    status = maintainer.maintain_source(maintenance_store)
                if status != "completed":
                    result.fail()
                    continue
            with _phase(f"ingest:{adapter.source_name()}"):
                if isinstance(adapter, ChangeSourceAdapter):
                    run = ingest_changes(ingest_store, adapter, commit_batch_size=commit_batch_size)
                else:
                    run = ingest_source(ingest_store, adapter, commit_batch_size=commit_batch_size)
            result.ingest_runs.append(run)
            if run.status == "failed":
                continue
            if isinstance(adapter, YouTubePlaylistAdapter):
                from rumen.youtube_enrichment import (
                    YouTubeTranscriptApiProvider,
                    enrich_youtube_transcripts,
                    reconcile_youtube_membership,
                    refresh_youtube_metadata,
                )

                lifecycle = reconcile_youtube_membership(maintenance_store, adapter, now=now)
                refresh = refresh_youtube_metadata(maintenance_store, adapter, now=now)
                lifecycle.metadata_refreshed += refresh.metadata_refreshed
                lifecycle.metadata_failures += refresh.metadata_failures
                lifecycle.warnings.extend(refresh.warnings)
                if adapter.transcript_mode == "unofficial_captions":
                    provider = transcript_provider or YouTubeTranscriptApiProvider()
                    enrichment = enrich_youtube_transcripts(
                        maintenance_store, adapter, provider, now=now
                    )
                    lifecycle.transcript_created += enrichment.transcript_created
                    lifecycle.transcript_not_found += enrichment.transcript_not_found
                    lifecycle.transcript_retries += enrichment.transcript_retries
                    lifecycle.transcript_blocked += enrichment.transcript_blocked
                    lifecycle.warnings.extend(enrichment.warnings)
                result.youtube[adapter.source_name()] = {
                    "states_created": lifecycle.states_created,
                    "metadata_refreshed": lifecycle.metadata_refreshed,
                    "metadata_failures": lifecycle.metadata_failures,
                    "removals": lifecycle.removals,
                    "transcript_created": lifecycle.transcript_created,
                    "transcript_not_found": lifecycle.transcript_not_found,
                    "transcript_retries": lifecycle.transcript_retries,
                    "transcript_blocked": lifecycle.transcript_blocked,
                    "warnings": lifecycle.warnings,
                }

    failed_runs = [run for run in result.ingest_runs if run.status == "failed"]
    result.failed_sources = [run.source for run in failed_runs]
    if failed_runs and len(failed_runs) == len(result.ingest_runs):
        for run in failed_runs:
            result.fail(
                transient=(run.diagnostics or {}).get("failure_class") == FAILURE_CLASS_TRANSIENT
            )

    budgeted = BudgetedLlmCommand(llm_command, max_calls=max_llm_calls) if llm_command else None
    with storage.classification() as classification:
        result.classification_pass_id = classification.start_classification_pass(
            report_metadata=classification_report_metadata(reports),
            tau_class=tau_class,
            classifier_path=classifier_path,
        )
        try:
            with _phase("classify"):
                result.classified = classify_pending_items(
                    classification,
                    reports=reports,
                    llm_command=budgeted,
                    tau_class=tau_class,
                    out_of_scope=out_of_scope,
                    commit_batch_size=commit_batch_size,
                    classify_write_max_attempts=classify_write_max_attempts,
                    classify_write_retry_backoff_seconds=classify_write_retry_backoff_seconds,
                )
            classification.complete_classification_pass()
        except Exception as exc:
            classification.fail_classification_pass("".join(traceback.format_exception(exc)))
            result.fail(transient=isinstance(exc, OperationalError))
            return result
        if classifier_escalation_alarm_threshold is not None:
            result.classifier_alarms = classification.classification_alarms(
                classifier_escalation_alarm_threshold
            )
    if budgeted is not None:
        result.llm_calls = budgeted.calls
        result.llm_failures = budgeted.failures
        result.llm_budget_tripped = budgeted.breaker_open or (
            budgeted.unexpected_calls >= budgeted.max_calls
        )
    with _phase("keyword_filter"), storage.keyword_filter() as keyword_store:
        result.filtered = filter_keywords(keyword_store, commit_batch_size=commit_batch_size)
    with _phase("group"), storage.grouping() as grouping_store:
        result.grouped = group_pending(
            grouping_store,
            tau_high=tau_high,
            tau_low=tau_low,
            commit_batch_size=commit_batch_size,
            resolve_redirect=resolve_redirect,
            residue_window_days=residue_window_days,
            now=now,
        )
    with _phase("rank"):
        ranked = rank_stored_topics(
            storage,
            profile,
            now=now,
            lambda_mmr=mmr_lambda,
            exploration_fraction=exploration_fraction,
            half_life_days=half_life_days,
            default_half_life_days=default_half_life_days,
            commit_batch_size=commit_batch_size,
        )
    result.ranked_count = len(ranked)
    try:
        from importlib import import_module

        hook = getattr(
            import_module(f"{__package__}._operator_cli"),
            "run_post_pipeline_hooks",
            None,
        )
        if callable(hook):
            hook(storage)
    except ModuleNotFoundError:
        pass
    except Exception as exc:
        logger.warning("post-run hook failed (%s)", type(exc).__name__)
    return result


def run_digest(
    session: Session,
    *,
    period_start: datetime,
    period_end: datetime,
    llm_command: LlmCommand | None = None,
    top_n: int = 20,
    force: bool = False,
    extractive: bool = True,
    section_map: dict[str, str] | None = None,
    model_used: str = "unspecified",
    local_polish: bool = False,
    local_model_id: str | None = None,
) -> Digest:
    store = SqlAlchemyCurationStore(session)
    digest = run_digest_with_store(
        store,
        period_start=period_start,
        period_end=period_end,
        llm_command=llm_command,
        top_n=top_n,
        force=force,
        extractive=extractive,
        section_map=section_map,
        model_used=model_used,
        local_polish=local_polish,
        local_model_id=local_model_id,
    )
    return store.legacy_digest(digest.id)


def run_digest_with_store(
    store: CurationStore,
    *,
    period_start: datetime,
    period_end: datetime,
    llm_command: LlmCommand | None = None,
    top_n: int = 20,
    force: bool = False,
    extractive: bool = True,
    section_map: dict[str, str] | None = None,
    model_used: str = "unspecified",
    local_polish: bool = False,
    local_model_id: str | None = None,
) -> StoredDigest:
    """Produce exactly one digest per period. Re-invocation is a no-op unless ``force``.

    Defaults to the **extractive** zero-LLM path (D-17) — the digest no longer hard-depends
    on a hosted LLM. ``extractive=False`` uses the LLM-synthesis path and requires
    ``llm_command`` (raises ``ValueError`` otherwise)."""
    existing = store.find_digest(period_start, period_end)
    if existing is not None and not force:
        return existing

    entity_ids, suppressed_count = store.digest_inputs(period_start, period_end, top_n)
    if extractive:
        digest = synthesize_extractive_with_store(
            store,
            entity_ids=entity_ids,
            period_start=period_start,
            period_end=period_end,
            llm_command=llm_command,
            section_map=section_map,
            suppressed_count=suppressed_count,
        )
        if local_polish and llm_command is not None and local_model_id is not None:
            polished = polish_digest_with_store(
                store, digest=digest, llm_command=llm_command, model_used=local_model_id
            )
            return polished or digest
        return digest
    if llm_command is None:
        raise ValueError("run_digest(extractive=False) requires an llm_command")
    return synthesize_with_store(
        store,
        llm_command=llm_command,
        entity_ids=entity_ids,
        period_start=period_start,
        period_end=period_end,
        suppressed_count=suppressed_count,
        model_used=model_used,
    )


@dataclass(slots=True)
class TitlesGenerateResult:
    eligible: int = 0
    processed: int = 0
    heuristic_success: int = 0
    ladder_success: int = 0
    deferred: int = 0
    budget_exhausted: int = 0


def run_titles_generate(session: Session, config: PipelineConfig) -> TitlesGenerateResult:
    return run_titles_generate_with_store(SqlAlchemyCurationStore(session), config)


def run_titles_generate_with_store(
    store: CurationStore, config: PipelineConfig
) -> TitlesGenerateResult:
    threshold = config.title_pregeneration_relevance_threshold
    eligible, entity_ids = store.title_candidates(
        threshold, config.title_pregeneration_max_entities
    )
    result = TitlesGenerateResult(eligible=eligible)
    budget = None
    if config.llm_command is not None:
        limit = config.title_pregeneration_max_llm_calls
        budget = BudgetedLlmCommand(
            config.llm_command, max_calls=limit, max_consecutive_failures=limit
        )

    for entity_id in entity_ids:
        entity = store.title_candidate(entity_id, threshold)
        if entity is None:
            continue
        calls_before = budget.calls if budget is not None else 0
        title = resolve_display_title(entity, entity.sources, budget, defer_on_failure=True)
        result.processed += 1
        if title is None:
            if budget is not None and calls_before >= budget.max_calls:
                result.budget_exhausted += 1
            continue

        if store.save_generated_title(entity_id, entity.updated_at, threshold, title):
            if budget is not None and budget.calls > calls_before:
                result.ladder_success += 1
            else:
                result.heuristic_success += 1

    result.deferred = result.eligible - result.heuristic_success - result.ladder_success
    return result


def run_taxonomy_audit(
    session: Session,
    *,
    llm_command: LlmCommand | None,
    crowded_item_threshold: int = 100,
    sparse_item_threshold: int = 0,
    duplicate_similarity_threshold: float = 0.92,
    audit_run_id: str | None = None,
) -> TaxonomyAuditResult:
    return run_taxonomy_audit_with_store(
        SqlAlchemyCurationStore(session),
        llm_command=llm_command,
        crowded_item_threshold=crowded_item_threshold,
        sparse_item_threshold=sparse_item_threshold,
        duplicate_similarity_threshold=duplicate_similarity_threshold,
        audit_run_id=audit_run_id,
    )


def run_taxonomy_audit_with_store(
    store: CurationStore,
    *,
    llm_command: LlmCommand | None,
    crowded_item_threshold: int = 100,
    sparse_item_threshold: int = 0,
    duplicate_similarity_threshold: float = 0.92,
    audit_run_id: str | None = None,
) -> TaxonomyAuditResult:
    """Run the separate D-23 scheduled maintenance job (never part of ``rumen run``)."""
    from rumen.taxonomy.audit import audit_taxonomy

    with _phase("taxonomy-audit"):
        return audit_taxonomy(
            store,
            llm_command=llm_command,
            crowded_item_threshold=crowded_item_threshold,
            sparse_item_threshold=sparse_item_threshold,
            duplicate_similarity_threshold=duplicate_similarity_threshold,
            audit_run_id=audit_run_id,
        )

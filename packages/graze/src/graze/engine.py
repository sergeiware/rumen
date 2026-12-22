"""Core crawl engine composing drivers, sources, patterns, pacing, triage, and sinks."""

from __future__ import annotations

import stat
from collections.abc import Sequence
from typing import Any

from graze.actions.chrome_bookmarks import ChromeBookmarksSink, SqliteBookmarkQueue
from graze.config import GrazeConfig, PatternConfig
from graze.convergence import ConvergenceController
from graze.models import DiscoveredItem, ExplorationRun, utc_now
from graze.pacing import BudgetExhaustedError, CircuitOpenError, PacingController
from graze.patterns.base import ExplorationPattern, TopicProvider, TopicSeed
from graze.patterns.breadth import BreadthPattern
from graze.patterns.depth import DepthPattern
from graze.patterns.profile import ProfilePattern
from graze.patterns.topics import (
    ChatSessionTopicProvider,
    CompositeTopicProvider,
    DynamicTopicDiscoverer,
    MemoryTopicProvider,
    RumenGraphTopicProvider,
    StaticTopicProvider,
)
from graze.redaction import Redactor
from graze.sinks.email_digest import EmailDigestCompiler
from graze.sinks.substack_digest import SubstackDraftCompiler
from graze.sources.base import ProfileSummary, SourceAdapter, SourceItem
from graze.sources.bluesky import BlueskyAdapter
from graze.sources.google_news import GoogleNewsAdapter
from graze.sources.hacker_news import HackerNewsAdapter
from graze.sources.reddit import RedditAdapter
from graze.sources.rss import RssAdapter
from graze.store import StorageBackend, open_storage_backend
from graze.triage import TriageAgent
from graze.ui_map import InterfaceDriftError

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_TRANSIENT = 75
EXIT_CONFIG = 78


def source_item_to_discovered(
    item: SourceItem,
    *,
    pattern_name: str = "",
    profile_id: str = "",
) -> DiscoveredItem:
    """Convert a SourceAdapter SourceItem into a persistent DiscoveredItem."""
    return DiscoveredItem(
        source=item.source,
        source_id=item.external_id,
        url=item.url,
        title=item.title,
        body=item.text,
        author=item.author,
        author_handle=item.author_handle,
        published_at=item.published_at,
        score=item.score,
        topics=list(item.topics),
        lead_urls=list(item.links),
        parent_id=item.parent_id,
        pattern_name=pattern_name or item.pattern,
        profile_id=profile_id or item.profile_id,
        metadata=dict(item.metadata),
    )


def build_default_adapters() -> dict[str, SourceAdapter]:
    """Build the default keyless public HTTP source adapters."""
    return {
        "google_news": GoogleNewsAdapter(),
        "hacker_news": HackerNewsAdapter(),
        "rss": RssAdapter(),
        "reddit": RedditAdapter(),
        "bluesky": BlueskyAdapter(),
    }


def _pattern_for_config(cfg: PatternConfig) -> ExplorationPattern:
    if cfg.kind == "depth":
        return DepthPattern()
    if cfg.kind == "profile":
        return ProfilePattern()
    return BreadthPattern()


class _PacedSourceAdapter:
    """Wraps a SourceAdapter so every read enforces circuit breaker and rolling 24h read budget."""

    def __init__(
        self,
        adapter: SourceAdapter,
        *,
        pacing: PacingController,
        profile_id: str,
    ) -> None:
        self._adapter = adapter
        self._pacing = pacing
        self._profile_id = profile_id
        self.source_name = adapter.source_name

    async def fetch_feed(
        self,
        *,
        limit: int = 50,
        cursor: str | None = None,
        **kwargs: Any,
    ) -> list[SourceItem]:
        await self._pacing.wait_before_action(self._profile_id, "read")
        return await self._adapter.fetch_feed(limit=limit, cursor=cursor, **kwargs)

    async def search(
        self,
        query: str,
        *,
        limit: int = 50,
        **kwargs: Any,
    ) -> list[SourceItem]:
        await self._pacing.wait_before_action(self._profile_id, "read")
        return await self._adapter.search(query, limit=limit, **kwargs)

    async def fetch_thread(
        self,
        item_id: str,
        *,
        limit: int = 50,
        **kwargs: Any,
    ) -> list[SourceItem]:
        await self._pacing.wait_before_action(self._profile_id, "read")
        return await self._adapter.fetch_thread(item_id, limit=limit, **kwargs)

    async def fetch_profile(
        self,
        handle: str,
        *,
        limit: int = 20,
        **kwargs: Any,
    ) -> ProfileSummary:
        await self._pacing.wait_before_action(self._profile_id, "read")
        return await self._adapter.fetch_profile(handle, limit=limit, **kwargs)


class CrawlEngine:
    """Orchestrates bounded exploration runs, triage scoring, persistence, and digests."""

    def __init__(
        self,
        config: GrazeConfig,
        *,
        store: StorageBackend | None = None,
        adapters: dict[str, SourceAdapter] | None = None,
        redactor: Redactor | None = None,
        pacing: PacingController | None = None,
        triage: TriageAgent | None = None,
    ) -> None:
        self._config = config
        self._redactor = redactor or Redactor(
            identities_file=config.privacy.protected_identities_file or None
        )
        self._owns_store = store is None
        self._store: StorageBackend = store or open_storage_backend(config, redactor=self._redactor)
        self._adapters: dict[str, SourceAdapter] = (
            dict(adapters) if adapters is not None else build_default_adapters()
        )
        self._pacing = pacing or PacingController(config.pacing, store=self._store)
        self._triage = triage or TriageAgent(
            config.triage,
            redactor=self._redactor,
            diagnostics_dir=config.run.diagnostics_dir,
            store=self._store,
        )

    @property
    def config(self) -> GrazeConfig:
        """Return the active GrazeConfig."""
        return self._config

    @property
    def store(self) -> StorageBackend:
        """Return the active StorageBackend."""
        return self._store

    @property
    def redactor(self) -> Redactor:
        """Return the active Redactor."""
        return self._redactor

    @property
    def pacing(self) -> PacingController:
        """Return the active PacingController."""
        return self._pacing

    def close(self) -> None:
        """Close owned store resources."""
        if self._owns_store:
            self._store.close()

    def __enter__(self) -> CrawlEngine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    async def resolve_topics(self, extra_topics: Sequence[str] = ()) -> list[TopicSeed]:
        """Collect and rank seed topics from all configured TopicProviders."""
        providers: list[TopicProvider] = []
        combined_static = [*extra_topics, *self._config.topics.static_topics]
        if combined_static:
            providers.append(StaticTopicProvider(combined_static))
        if self._config.topics.rumen_sources_socket:
            providers.append(RumenGraphTopicProvider(self._config.topics.rumen_sources_socket))
        if self._config.topics.memory_paths:
            providers.append(MemoryTopicProvider(self._config.topics.memory_paths))
        if self._config.topics.session_paths:
            providers.append(ChatSessionTopicProvider(self._config.topics.session_paths))
        if not providers:
            return []
        composite = CompositeTopicProvider(providers)
        return await composite.get_topics(limit=self._config.topics.max_topics_per_run)

    async def run(
        self,
        *,
        dry_run: bool | None = None,
        sources: Sequence[str] | None = None,
        topics: Sequence[str] | None = None,
        max_items: int | None = None,
    ) -> ExplorationRun:
        """Execute one bounded exploration run across enabled patterns and sources."""
        effective_dry_run = self._config.run.dry_run if dry_run is None else dry_run
        effective_max_items = max_items or self._config.run.max_total_items
        source_filter = {s.strip().lower() for s in sources} if sources else None

        run = ExplorationRun(
            dry_run=effective_dry_run,
            status="running",
            metadata={"sources_filter": sorted(source_filter) if source_filter else []},
        )
        self._store.save_run(run)

        convergence = ConvergenceController(
            self._config.convergence,
            max_duration_seconds=float(self._config.run.max_duration_seconds),
            max_items=effective_max_items,
        )
        seed_topics = await self.resolve_topics(extra_topics=topics or ())
        seed_terms = [seed.term for seed in seed_topics]
        patterns = self._select_patterns(source_filter)

        total_discovered = 0
        total_new = 0
        stop_reason = "completed"
        collected_source_items: list[SourceItem] = []
        discovered_topics: list[str] = []
        source_errors: dict[str, str] = {}

        try:
            for pattern_cfg in patterns:
                decision = convergence.check(current_depth=pattern_cfg.max_depth)
                if decision.should_stop:
                    stop_reason = decision.reason
                    break

                adapter = self._adapters.get(pattern_cfg.source)
                if adapter is None:
                    continue

                profile_id = self._profile_id_for_source(pattern_cfg.source)
                can_go, block_reason = self._pacing.circuit_breaker.can_proceed(profile_id)
                if not can_go:
                    run.status = "halted"
                    stop_reason = f"circuit_open:{block_reason}"
                    break

                pattern = _pattern_for_config(pattern_cfg)
                remaining_budget = max(1, effective_max_items - total_discovered)
                pattern_limit = min(pattern_cfg.max_items, remaining_budget)
                paced_adapter = _PacedSourceAdapter(
                    adapter,
                    pacing=self._pacing,
                    profile_id=profile_id,
                )
                try:
                    result = await pattern.run(
                        paced_adapter,
                        topics=seed_topics,
                        seed_items=collected_source_items,
                        max_items=pattern_limit,
                        max_depth=pattern_cfg.max_depth,
                    )
                except (CircuitOpenError, BudgetExhaustedError, InterfaceDriftError):
                    raise
                except Exception as exc:
                    source_errors[pattern_cfg.name] = f"{type(exc).__name__}: {exc}"
                    continue

                batch_total = 0
                batch_new = 0
                for raw_item in result.items:
                    if total_discovered >= effective_max_items:
                        stop_reason = "max_items_reached"
                        break
                    collected_source_items.append(raw_item)
                    discovered = source_item_to_discovered(
                        raw_item,
                        pattern_name=pattern_cfg.name,
                        profile_id=profile_id,
                    )
                    score = await self._triage.score_item(discovered, seed_topics=seed_terms)
                    merged_topics = sorted(set(discovered.topics) | set(score.matched_topics))
                    scored_item = discovered.model_copy(
                        update={
                            "score": score.score,
                            "topics": merged_topics,
                            "metadata": {
                                **discovered.metadata,
                                "triage_provider": score.provider,
                                "triage_rationale": score.rationale,
                            },
                        }
                    )
                    _, is_new = self._store.upsert_item(scored_item)
                    batch_total += 1
                    total_discovered += 1
                    if is_new:
                        batch_new += 1
                        total_new += 1

                decision = convergence.record_batch(
                    batch_total,
                    batch_new,
                    current_depth=pattern_cfg.max_depth,
                )
                if decision.should_stop:
                    stop_reason = decision.reason
                    break

            if self._config.topics.discover_new_topics and collected_source_items:
                discoverer = DynamicTopicDiscoverer()
                extra = discoverer.discover(
                    collected_source_items,
                    limit=self._config.topics.max_topics_per_run,
                )
                discovered_topics = [seed.term for seed in extra]

            if run.status == "running":
                run.status = "completed"
        except CircuitOpenError as exc:
            run.status = "halted"
            stop_reason = f"circuit_open:{exc}"
        except BudgetExhaustedError as exc:
            run.status = "halted"
            stop_reason = f"budget_exhausted:{exc}"
        except InterfaceDriftError as exc:
            triage_event = await self._triage.capture_drift_diagnostics(
                source=exc.source,
                intent=exc.intent,
                reason=exc.reason,
                run_id=run.run_id,
                screenshot_bytes=exc.screenshot_bytes,
                axtree=exc.axtree,
                page_url=exc.page_url,
                metadata=exc.metadata,
            )
            run.status = "halted"
            safe_intent = self._redactor.redact_text(exc.intent)
            stop_reason = f"interface_drift:{safe_intent}"
            run.metadata["triage_event_id"] = triage_event.event_id
            run.metadata["diagnostic_dir"] = triage_event.diagnostic_dir
        except Exception as exc:
            run.status = "failed"
            stop_reason = f"error:{type(exc).__name__}: {exc}"

        run.finished_at = utc_now()
        run.items_discovered = total_discovered
        run.items_new = total_new
        run.stop_reason = stop_reason
        run.metadata = {
            **run.metadata,
            "seed_topics": seed_terms,
            "discovered_topics": discovered_topics,
            "source_errors": source_errors,
        }
        self._store.save_run(run)
        return run

    def _select_patterns(self, source_filter: set[str] | None) -> list[PatternConfig]:
        configured = [p for p in self._config.patterns if p.enabled]
        if configured:
            if source_filter is None:
                return configured
            filtered = [p for p in configured if p.source.lower() in source_filter]
            if filtered:
                return filtered
        target_sources = sorted(source_filter) if source_filter else sorted(self._adapters.keys())
        return [
            PatternConfig(
                name=f"default_{src}",
                kind="breadth",
                source=src,
                max_items=min(25, self._config.run.max_total_items),
            )
            for src in target_sources
            if src in self._adapters
        ]

    def _profile_id_for_source(self, source: str) -> str:
        for profile in self._config.profiles:
            if profile.source == source and profile.enabled:
                return profile.id
        return f"public:{source}"

    async def compile_digests(
        self,
        *,
        items: Sequence[DiscoveredItem] | None = None,
        run: ExplorationRun | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Compile email, Substack draft, and Chrome bookmark artifacts from stored items."""
        selected = list(items) if items is not None else self._store.list_items(limit=limit)
        active_run = run or self._store.latest_run() or ExplorationRun(status="completed")
        outputs: dict[str, Any] = {"item_count": len(selected)}

        email_dir = GrazeConfig.resolve_path(self._config.sinks.email_digest_dir)
        email_compiler = EmailDigestCompiler(output_dir=email_dir)
        outputs["email"] = email_compiler.write(selected)

        substack_dir = GrazeConfig.resolve_path(self._config.sinks.substack_draft_dir)
        substack_compiler = SubstackDraftCompiler(output_dir=substack_dir)
        outputs["substack"] = substack_compiler.write(selected)

        if self._config.actions.allow_chrome_bookmark:
            high_score = [
                item
                for item in selected
                if item.score >= self._config.actions.min_score_to_bookmark
            ]
            export_path = GrazeConfig.resolve_path(self._config.actions.chrome_export_path)
            queue_db = export_path.parent / "chrome_bookmarks_queue.db"
            queue = SqliteBookmarkQueue(queue_db)
            sink = ChromeBookmarksSink(
                export_path,
                queue_store=queue,
                allow_chrome_bookmark=True,
                dry_run=active_run.dry_run,
            )
            outputs["chrome_bookmarks"] = sink.export_items(high_score)

        return outputs

    def status(self) -> dict[str, Any]:
        """Return a structured summary of store items, latest run, circuits, and triage events."""
        latest = self._store.latest_run()
        items = self._store.list_items(limit=500)
        by_source: dict[str, int] = {}
        for item in items:
            by_source[item.source] = by_source.get(item.source, 0) + 1

        circuits: dict[str, dict[str, Any]] = {}
        profile_ids = [p.id for p in self._config.profiles] or [
            f"public:{src}" for src in sorted(self._adapters.keys())
        ]
        for pid in profile_ids:
            state = self._pacing.circuit_breaker.get_state(pid)
            circuits[pid] = {
                "state": state.state,
                "reason": state.reason,
                "resume_after": state.resume_after.isoformat() if state.resume_after else None,
            }

        triage_events = self._store.list_triage_events(limit=10)
        storage_info = self._store.storage_status().to_dict()
        return {
            "db_path": str(GrazeConfig.resolve_path(self._config.run.db_path)),
            "storage": storage_info,
            "items_total": len(items),
            "items_by_source": by_source,
            "latest_run": latest.model_dump(mode="json") if latest is not None else None,
            "circuits": circuits,
            "recent_triage_events": len(triage_events),
        }

    def doctor(self) -> tuple[int, dict[str, Any]]:
        """Run self-diagnostics and return (exit_code, report) using standard ops exit codes."""
        checks: dict[str, Any] = {}
        exit_code = EXIT_OK

        db_path = GrazeConfig.resolve_path(self._config.run.db_path)
        checks["db"] = {"path": str(db_path), "tables": sorted(self._store.table_names())}
        checks["storage"] = self._store.storage_status().to_dict()

        identities_raw = self._config.privacy.protected_identities_file
        if identities_raw:
            identities_path = GrazeConfig.resolve_path(identities_raw)
            if identities_path.exists():
                mode = stat.S_IMODE(identities_path.stat().st_mode)
                perms_ok = (mode & 0o077) == 0
                checks["privacy"] = {
                    "path": str(identities_path),
                    "mode": oct(mode),
                    "ok": perms_ok,
                }
                if not perms_ok:
                    exit_code = EXIT_CONFIG
            else:
                checks["privacy"] = {"path": str(identities_path), "ok": True, "exists": False}
        else:
            checks["privacy"] = {"configured": False, "ok": True}

        open_circuits: list[str] = []
        for profile in self._config.profiles:
            state = self._pacing.circuit_breaker.get_state(profile.id)
            if state.state == "OPEN":
                open_circuits.append(f"{profile.id}:{state.reason}")
        checks["circuits"] = {"open": open_circuits, "ok": not open_circuits}
        if open_circuits and exit_code == EXIT_OK:
            exit_code = EXIT_TRANSIENT

        diag_dir = GrazeConfig.resolve_path(self._config.run.diagnostics_dir)
        diag_ok = True
        if diag_dir.exists():
            mode = stat.S_IMODE(diag_dir.stat().st_mode)
            diag_ok = (mode & 0o077) == 0
        checks["diagnostics_dir"] = {"path": str(diag_dir), "ok": diag_ok}
        if not diag_ok and exit_code == EXIT_OK:
            exit_code = EXIT_CONFIG

        checks["adapters"] = sorted(self._adapters.keys())
        checks["exit_code"] = exit_code
        checks["ok"] = exit_code == EXIT_OK
        return exit_code, checks

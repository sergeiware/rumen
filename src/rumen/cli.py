"""``rumen`` console entrypoint (design Stage 7 / T-09, AD-2).

Scheduler- and host-agnostic engine CLI.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

from sqlalchemy.orm import Session

from rumen.backlog_mining.notifications import NotificationChannel
from rumen.mcp_tools import (
    get_feed_digest,
    get_feed_items,
    get_feed_status,
)
from rumen.sources_api import cli as sources_api_cli
from rumen.storage import GRAPH_LIMITS, GRAPH_RELATIONSHIPS, SqlAlchemyCurationStore
from rumen.views import UnknownViewError

if TYPE_CHECKING:
    from rumen.config import PipelineConfig
    from rumen.evidence_export import Scrubber
    from rumen.storage import CurationStore, StoredDigest

NotificationChannelResolver = Callable[[], tuple[NotificationChannel | None, BaseException | None]]


def _resolve_notification_channel(
    resolver: NotificationChannelResolver | None,
) -> tuple[NotificationChannel | None, BaseException | None]:
    """Receive an already-resolved deployment channel without importing deployment code."""
    if resolver is None:
        return None, None
    try:
        return resolver()
    except BaseException as exc:
        return None, exc


def _graph_bound(option: str) -> Callable[[str], int]:
    maximum = GRAPH_LIMITS[option]

    def parse(value: str) -> int:
        number = int(value)
        if not 1 <= number <= maximum:
            raise argparse.ArgumentTypeError(f"{option} must be between 1 and {maximum}")
        return number

    return parse


def _build_parser(
    register: Callable[[argparse._SubParsersAction], None] | None = None,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rumen", description="rumen engine CLI")
    sub = parser.add_subparsers(dest="group", required=True)
    web = sub.add_parser("web", help="serve the run-status page")
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8000)
    web.add_argument("--config", default=os.environ.get("RUMEN_CONFIG"))
    feed = sub.add_parser("feed", help="feed views + digest").add_subparsers(
        dest="command", required=True
    )

    items = feed.add_parser("items", help="list items for a view or ad-hoc filter")
    items.add_argument("--view")
    items.add_argument("--category")
    items.add_argument("--source")
    items.add_argument("--since")
    items.add_argument("--limit", type=int)

    related = sub.add_parser(
        "related-items",
        help="show related curated items and the evidence for each path",
        description="Find an item ID with 'rumen feed items --limit 10'.",
        epilog="Example for item 1: rumen related-items 1 --relationship links_to",
    )
    related.add_argument("item_id", type=int)
    for option, default, description in (
        ("hops", 3, "maximum path length"),
        ("expansion", 10, "maximum edges per node"),
        ("limit", 10, "maximum related items"),
    ):
        related.add_argument(
            f"--{option}",
            type=_graph_bound(option),
            default=default,
            metavar=f"1..{GRAPH_LIMITS[option]}",
            help=f"{description} (default %(default)s)",
        )
    related.add_argument(
        "--relationship",
        choices=GRAPH_RELATIONSHIPS,
        metavar="TYPE",
        help="follow only this edge type (%(choices)s)",
    )

    feed.add_parser("digest", help="show the latest digest (JSON)")
    feed.add_parser("status", help="ingestion run status")
    health = feed.add_parser(
        "health", help="per-source freshness verdict; exits 1 when any source is stale"
    )
    health.add_argument("--max-age-hours", type=float, default=36.0)
    health.add_argument("--lookback-days", type=int, default=30)
    health.add_argument(
        "--digest-max-age-hours",
        type=float,
        default=None,
        help="also fail when the newest digest is older than this (off by default)",
    )
    health.add_argument("--json", action="store_true")

    reddit = sub.add_parser("reddit", help="Reddit source operations").add_subparsers(
        dest="reddit_command", required=True
    )
    purge = reddit.add_parser("purge", help="permanently remove one Reddit profile")
    purge.add_argument("--profile", required=True)
    purge.add_argument("--confirm", action="store_true")
    purge.add_argument("--config", default=os.environ.get("RUMEN_CONFIG"))

    rate = feed.add_parser("rate", help="rate a topic entity (-1/0/1)")
    rate.add_argument("entity_id", type=int)
    rate.add_argument("rating", type=int)

    classify = sub.add_parser(
        "classify", help="taxonomy classification review tools"
    ).add_subparsers(dest="classify_command", required=True)
    review = classify.add_parser("review", help="accept a complete human item/facet review")
    review.add_argument("item_table", choices=("feed_items", "topic_entities"))
    review.add_argument("item_id", type=int)
    review.add_argument("facet")
    review.add_argument("--concept", dest="concept_ids", action="append", type=int, required=True)
    review.add_argument("--actor", required=True)
    review.add_argument("--rationale", required=True)
    review.add_argument("--route", choices=("route", "keep"))
    review.add_argument("--config", default=os.environ.get("RUMEN_CONFIG"))
    metrics = classify.add_parser("metrics", help="show completed classifier telemetry snapshots")
    metrics.add_argument("--config", default=os.environ.get("RUMEN_CONFIG"))
    metrics.add_argument("--since", help="inclusive ISO-8601 snapshot start")
    metrics.add_argument("--until", help="inclusive ISO-8601 snapshot start")

    run_p = sub.add_parser("run", help="run the full sync→classify→ingest→group→rank chain")
    run_p.add_argument("--config", default=os.environ.get("RUMEN_CONFIG"))
    run_p.add_argument(
        "--digest",
        action="store_true",
        help="also synthesize the period digest after the run (end-to-end refresh + digest)",
    )

    backlog = sub.add_parser("backlog", help="backlog-mining operations").add_subparsers(
        dest="backlog_command", required=True
    )
    mine = backlog.add_parser("mine", help="run standalone backlog mining")
    mine.add_argument("--config", default=os.environ.get("RUMEN_CONFIG"))
    list_candidates = backlog.add_parser("list", help="list candidate drafts and approved handoffs")
    list_candidates.add_argument("--state")
    show_candidate = backlog.add_parser("show", help="show one candidate's review evidence")
    show_candidate.add_argument("candidate")
    review_candidate = backlog.add_parser("review", help="record one candidate disposition")
    review_candidate.add_argument("candidate")
    review_candidate.add_argument("--action", required=True)
    review_candidate.add_argument("--actor", required=True)
    review_candidate.add_argument("--rationale", required=True)
    review_candidate.add_argument("--create-cc-task", action="store_true")
    review_candidate.add_argument("--cc-session")
    review_candidate.add_argument(
        "--promote-as", choices=("new", "related", "shared-epic", "update", "status")
    )
    review_candidate.add_argument("--existing-task")
    review_candidate.add_argument("--operation-id")
    review_candidate.add_argument("--body-file")
    review_candidate.add_argument(
        "--task-status", choices=("open", "in_progress", "blocked", "deferred", "closed")
    )
    review_candidate.add_argument("--reason")
    review_candidate.add_argument("--new-task-title")
    review_candidate.add_argument("--new-task-description-file")
    review_candidate.add_argument("--new-task-priority", type=int, choices=range(5))
    review_candidate.add_argument("--new-task-status")
    review_candidate.add_argument("--epic-title")
    review_candidate.add_argument("--epic-description-file")
    review_candidate.add_argument("--epic-priority", type=int, choices=range(5))
    review_candidate.add_argument("--epic-status")
    review_candidate.add_argument("--approved-plan")
    review_candidate.add_argument("--confirm-plan")
    review_candidate.add_argument("--config", default=os.environ.get("RUMEN_CONFIG"))
    auto_review = backlog.add_parser(
        "auto-review", help="triage drafts with the actionability judge"
    )
    auto_review.add_argument(
        "--config",
        default=os.environ.get("RUMEN_CONFIG"),
        help="Rumen config file (defaults to RUMEN_CONFIG)",
    )
    release = backlog.add_parser("release", help="release approved drafts into one Beads store")
    release.add_argument("--store-directory", type=Path, default=Path("."))
    release.add_argument("--candidate", type=int)
    release.add_argument("--existing-task", help="select a store:key for --candidate")
    release.add_argument("--actor", help="accepting actor, required when applying")
    release.add_argument("--rationale", help="acceptance rationale, required when applying")
    release.add_argument("--dry-run", action="store_true", help="preview actions without filing")
    run_p.add_argument(
        "--local-polish",
        action="store_true",
        help="after --digest, locally polish extractive prose when this AI_HOST has a local model",
    )
    run_p.add_argument(
        "--digest-period-days",
        type=int,
        default=7,
        help="digest look-back window in days when --digest is set (default 7)",
    )

    dig_p = sub.add_parser("digest", help="synthesize the period digest")
    send_p = sub.add_parser("digest-send", help="email the stored digest for the period")
    for period_parser in (dig_p, send_p):
        period_parser.add_argument(
            "--config",
            default=os.environ.get("RUMEN_CONFIG"),
            help="read configuration from this JSON file, defaulting to RUMEN_CONFIG",
        )
        period_parser.add_argument("--period-start", help="ISO 8601 period start")
        period_parser.add_argument("--period-end", help="ISO 8601 period end")
        period_parser.add_argument(
            "--week-of", metavar="YYYY-MM-DD", help="use the week ending on this date's Monday UTC"
        )
    dig_p.add_argument("--force", action="store_true")
    dig_p.add_argument(
        "--abstractive",
        action="store_true",
        help="use LLM synthesis instead of the default zero-LLM extractive path (needs llm_command)",
    )
    dig_p.add_argument(
        "--local-polish",
        action="store_true",
        help="locally polish extractive prose when this AI_HOST has a local model",
    )

    fit_p = sub.add_parser(
        "fit-classifier", help="fit + persist the per-facet HMC classifier bundle"
    )
    fit_p.add_argument("--config", default=os.environ.get("RUMEN_CONFIG"))
    fit_p.add_argument("--out", help="artifact path (overrides config classifier_path)")
    fit_p.add_argument("--holdout", type=float, default=0.2, help="held-out fraction (default 0.2)")
    fit_p.add_argument("--facet", action="append", help="fit only this facet (repeatable)")
    fit_p.add_argument(
        "--seed-existing",
        action="store_true",
        help="train on the stored llm and rule labels as bootstrap:seed-llm and bootstrap:seed-rule",
    )
    fit_p.add_argument(
        "--gold-file", help="JSONL of provisional gold:* labels; human rows still take precedence"
    )
    fit_p.add_argument(
        "--teacher-file", help="JSONL written by `rumen teacher-pass`, used as bootstrap labels"
    )
    fit_p.add_argument(
        "--model",
        choices=("centroid", "head"),
        default="centroid",
        help="tier-1 model: per-concept centroids, or a linear head with a cross-validated threshold",
    )
    fit_p.add_argument(
        "--target-precision",
        type=float,
        default=0.90,
        help="tau_class calibration target precision (default 0.90, per D-15)",
    )

    teacher_p = sub.add_parser(
        "teacher-pass", help="label a stratified item sample with the LLM teacher into a JSONL file"
    )
    teacher_p.add_argument("--config", default=os.environ.get("RUMEN_CONFIG"))
    teacher_p.add_argument("--facet", default="topic")
    teacher_p.add_argument("--count", type=int, default=3000)
    teacher_p.add_argument("--seed", type=int, default=0)
    teacher_p.add_argument("--workers", type=int, default=4)
    teacher_p.add_argument("--gold-file", help="provisional gold JSONL whose items are skipped")
    teacher_p.add_argument("--out", required=True, help="JSONL to append teacher labels to")

    sample_p = sub.add_parser(
        "gold-sample", help="write a stratified item sample for provisional gold adjudication"
    )
    sample_p.add_argument("--config", default=os.environ.get("RUMEN_CONFIG"))
    sample_p.add_argument("--facet", default="topic")
    sample_p.add_argument("--count", type=int, default=240)
    sample_p.add_argument("--seed", type=int, default=0)
    sample_p.add_argument("--out", required=True)

    audit_p = sub.add_parser(
        "taxonomy-audit", help="run the separate D-23 taxonomy self-healing maintenance audit"
    )
    audit_p.add_argument("--config", default=os.environ.get("RUMEN_CONFIG"))
    audit_p.add_argument(
        "--rollback-revision",
        type=int,
        help="restore one audit revision by id instead of running a new audit",
    )
    titles_p = sub.add_parser("titles-generate", help="pre-generate titles for ranked entities")
    titles_p.add_argument("--config", default=os.environ.get("RUMEN_CONFIG"))
    evidence = sub.add_parser("export-evidence", help="export scrubbed feed evidence to JSONL")
    evidence.add_argument("--out", type=Path, required=True, help="new JSONL output file")
    evidence.add_argument("--config", default=os.environ.get("RUMEN_CONFIG"))
    sources_api_cli.add_parser(sub)
    from rumen.capture.cli import build_capture_parser

    capture_p = build_capture_parser(
        sub.add_parser(
            "capture",
            help="capture a link or note into curation and the task store",
        )
    )
    capture_p.add_argument(
        "--db-dsn",
        default=os.environ.get("RUMEN_CAPTURE_DB_DSN") or os.environ.get("RUMEN_DB_DSN"),
        help="Capture write database DSN",
    )
    capture_p.add_argument(
        "--beads-dir",
        type=Path,
        default=Path.cwd(),
        help="Path to the Beads repository directory",
    )
    capture_p.add_argument(
        "--store-name",
        default=None,
        help="Expected Beads store name for duplicate target validation",
    )
    if register:
        register(sub)
    return parser


def run(
    argv: list[str],
    session: Session,
    *,
    notification_channel_resolver: NotificationChannelResolver | None = None,
) -> int:
    """Execute a CLI invocation against ``session``. Returns a process exit code."""
    args = _build_parser().parse_args(argv)
    return _run_parsed(
        args,
        SqlAlchemyCurationStore(session),
        notification_channel_resolver=notification_channel_resolver,
    )


def _run_parsed(
    args: argparse.Namespace,
    store: CurationStore,
    *,
    config: PipelineConfig | None = None,
    notification_channel_resolver: NotificationChannelResolver | None = None,
) -> int:
    if args.group == "related-items":
        result = store.related_items(
            args.item_id,
            hops=args.hops,
            expansion=args.expansion,
            limit=args.limit,
            relationship=args.relationship,
        )
        if result is None:
            print("error: item unavailable", file=sys.stderr)
            return 1
        print(json.dumps(result, indent=2))
        return 0
    if args.group == "run":
        return _cmd_run(
            args,
            store,
            config=config,
            notification_channel_resolver=notification_channel_resolver,
        )
    if args.group == "digest":
        return _cmd_digest(args, store)
    if args.group == "digest-send":
        return _cmd_digest_send(args, store)
    if args.group == "fit-classifier":
        return _cmd_fit_classifier(args, store)
    if args.group == "gold-sample":
        return _cmd_gold_sample(args, store)
    if args.group == "teacher-pass":
        return _cmd_teacher_pass(args, store)
    if args.group == "taxonomy-audit":
        return _cmd_taxonomy_audit(args, store)
    if args.group == "titles-generate":
        return _cmd_titles_generate(args, store, config=config)
    if args.group == "backlog":
        return _cmd_backlog(
            args,
            store,
            config=config,
            notification_channel_resolver=notification_channel_resolver,
        )
    if args.group == "reddit":
        return _cmd_reddit(args, store)
    if args.group == "classify":
        return _cmd_classify(args, store)
    if args.command == "items":
        try:
            items = get_feed_items(
                store,
                view=args.view,
                category=args.category,
                source=args.source,
                since=datetime.fromisoformat(args.since) if args.since else None,
                limit=args.limit,
            )
        except UnknownViewError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(items, indent=2))
        return 0
    if args.command == "digest":
        digest = get_feed_digest(store)
        if digest is None:
            print("error: no digest available", file=sys.stderr)
            return 1
        print(json.dumps(digest, indent=2))
        return 0
    if args.command == "status":
        status = get_feed_status(store)
        for row in status["runs"]:
            error = row["error_message"]
            warn = f"  [{error}]" if error else ""
            print(f"{row['source']}\t{row['status']}\thwm={row['high_water_mark']}{warn}")
        for row in status["maintenance"]:
            print(
                f"{row['source']}\tmaintenance={row['status']}\t"
                f"checked={row['items_checked']}\tpurged={row['items_purged']}"
            )
        for view in status["stale_views"]:
            stale_ids = ", ".join(map(str, view["concept_ids"]))
            print(f"view:{view['name']}  [stale filter: concept ids {stale_ids}]")
        return 0
    if args.command == "health":
        from rumen.health import check_health

        report = check_health(
            store,
            max_age_hours=args.max_age_hours,
            lookback_days=args.lookback_days,
            digest_max_age_hours=args.digest_max_age_hours,
        )
        if args.json:
            print(
                json.dumps(
                    {
                        "healthy": report.healthy,
                        "sources": [
                            {
                                "source": s.source,
                                "stale": s.stale,
                                "last_status": s.last_status,
                                "last_ok": s.last_ok.isoformat() if s.last_ok else None,
                                "age_hours": None if s.age_hours is None else round(s.age_hours, 1),
                            }
                            for s in report.sources
                        ],
                        "digest_generated_at": (
                            report.digest_generated_at.isoformat()
                            if report.digest_generated_at
                            else None
                        ),
                        "digest_stale": report.digest_stale,
                    },
                    indent=2,
                )
            )
        else:
            for s in report.sources:
                verdict = "STALE" if s.stale else "ok"
                last_ok = s.last_ok.isoformat() if s.last_ok else "never"
                age = "" if s.age_hours is None else f"\tage_h={s.age_hours:.1f}"
                print(f"{s.source}\t{verdict}\tlast_ok={last_ok}{age}\tlast_run={s.last_status}")
            digest_at = (
                report.digest_generated_at.isoformat() if report.digest_generated_at else "never"
            )
            print(f"digest\t{'STALE' if report.digest_stale else 'ok'}\tgenerated={digest_at}")
        return 0 if report.healthy else 1
    if args.command == "rate":
        try:
            result = store.rate_feed_entity(args.entity_id, args.rating)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(result))
        return 0
    return 2


def _cmd_reddit(args, store: CurationStore) -> int:
    if args.reddit_command != "purge":
        return 2
    if not args.confirm:
        print("error: rumen reddit purge requires --confirm", file=sys.stderr)
        return 1
    if not args.config:
        print(
            "error: --config (or RUMEN_CONFIG) is required for `rumen reddit purge`",
            file=sys.stderr,
        )
        return 1
    from rumen.config import load_config

    cfg = load_config(args.config)
    source = f"reddit:{args.profile}"
    maintainer = next(
        (item for item in cfg.source_maintainers if item.source_name() == source), None
    )
    if maintainer is None:
        print("error: Reddit profile is not enabled in configuration", file=sys.stderr)
        return 1
    with store.maintenance() as maintenance:
        removed = maintenance.terminate_reddit_source(source)
    print(json.dumps({"source": source, "items_purged": removed}))
    return 0


def _cmd_classify(args, store: CurationStore) -> int:
    if args.classify_command == "metrics":
        if not args.config:
            print(
                "error: --config (or RUMEN_CONFIG) is required for `rumen classify metrics`",
                file=sys.stderr,
            )
            return 1
        from rumen.config import load_config

        cfg = load_config(args.config)
        try:
            since = datetime.fromisoformat(args.since) if args.since else None
            until = datetime.fromisoformat(args.until) if args.until else None
        except ValueError as exc:
            print(f"error: invalid ISO-8601 timestamp: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                store.classifier_snapshots(
                    since=since,
                    until=until,
                    threshold=cfg.classifier_escalation_alarm_threshold,
                ),
                indent=2,
            )
        )
        return 0
    if args.classify_command != "review":
        return 2
    try:
        out_of_scope = frozenset()
        if args.config:
            from rumen.config import load_config

            out_of_scope = load_config(args.config).out_of_scope
        correction = store.record_classification_review(
            item_table=args.item_table,
            item_id=args.item_id,
            facet=args.facet,
            corrected_concept_ids=args.concept_ids,
            actor=args.actor,
            rationale=args.rationale,
            source="cli",
            out_of_scope=out_of_scope,
            route=args.route,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(correction))
    return 0


def _cmd_run(
    args,
    store: CurationStore,
    *,
    config: PipelineConfig | None = None,
    notification_channel_resolver: NotificationChannelResolver | None = None,
) -> int:
    from rumen.config import load_config
    from rumen.jobs import run_backlog_refresh, run_pipeline_with_store

    if not args.config:
        print("error: --config (or RUMEN_CONFIG) is required for `rumen run`", file=sys.stderr)
        return 1
    cfg = config if config is not None else load_config(args.config)
    reports = None
    if cfg.classifier_path:
        from rumen.classifier.fit import load_classifier
        from rumen.embeddings import resolve_tier1_embedder

        try:
            reports = load_classifier(
                cfg.classifier_path, provider=resolve_tier1_embedder(cfg.tier1_embedder)
            )
        except ValueError as exc:
            print(
                f"warning: HMC classifier bundle {cfg.classifier_path!r} is unusable ({exc}) — "
                "running Tier-0 plus facet-constrained Tier-2 only.",
                file=sys.stderr,
            )
        if reports is None:
            print(
                f"warning: HMC classifier bundle {cfg.classifier_path!r} not found — running "
                "Tier-0 plus facet-constrained Tier-2 only. Run `rumen fit-classifier` first.",
                file=sys.stderr,
            )
    pipeline_kwargs = dict(
        adapters=cfg.adapters,
        source_maintainers=cfg.source_maintainers,
        reports=reports,
        llm_command=cfg.llm_command,
        out_of_scope=cfg.out_of_scope,
        max_llm_calls=cfg.max_llm_calls,
        commit_batch_size=cfg.commit_batch_size,
        classify_write_max_attempts=cfg.classify_write_max_attempts,
        classify_write_retry_backoff_seconds=cfg.classify_write_retry_backoff_seconds,
        tau_class=cfg.tau_class,
        tau_high=cfg.tau_high,
        tau_low=cfg.tau_low,
        mmr_lambda=cfg.mmr_lambda,
        exploration_fraction=cfg.exploration_fraction,
        half_life_days=cfg.half_life_days,
        default_half_life_days=cfg.default_half_life_days,
        residue_window_days=cfg.residue_window_days,
        classifier_path=cfg.classifier_path,
        classifier_escalation_alarm_threshold=cfg.classifier_escalation_alarm_threshold,
    )
    mining_enabled = cfg.backlog_mining_enabled
    channel, channel_setup_error = (
        _resolve_notification_channel(notification_channel_resolver)
        if mining_enabled
        else (None, None)
    )
    refresh = (
        run_backlog_refresh(
            store,
            config=cfg,
            digest_enabled=bool(args.digest),
            digest_period_days=args.digest_period_days,
            local_polish=args.local_polish,
            local_model_id=(cfg.local_llm_by_host.get(cfg.ai_host) or {}).get("model_id"),
            channel=channel,
            channel_setup_error=channel_setup_error,
            **pipeline_kwargs,
        )
        if mining_enabled
        else None
    )
    result = (
        refresh.pipeline
        if refresh is not None
        else run_pipeline_with_store(store, **pipeline_kwargs)
    )
    print(
        json.dumps(
            {
                "ingested": {r.source: r.items_passed_filter for r in result.ingest_runs},
                "failed_sources": result.failed_sources,
                "skipped_for_host": cfg.skipped_for_host,
                "classified": result.classified,
                "grouped": result.grouped,
                "ranked": result.ranked_count,
                "llm_calls": result.llm_calls,
                "llm_failures": result.llm_failures,
                "classification_pass_id": result.classification_pass_id,
                "classifier_alarms": result.classifier_alarms,
                "youtube": result.youtube,
                "ok": result.ok,
            }
        )
    )
    for source in result.failed_sources:
        print(
            f"warning: ingestion failed for source {source!r}; see rumen feed status",
            file=sys.stderr,
        )
    if result.llm_budget_tripped:
        print(
            f"warning: Tier-2 LLM budget/breaker tripped ({result.llm_calls} calls, "
            f"{result.llm_failures} failures) — items left unclassified; check classifier "
            "routing or LLM quota.",
            file=sys.stderr,
        )
    for alarm in result.classifier_alarms:
        print(
            "alarm: classifier escalation rate "
            f"pass={result.classification_pass_id} facet={alarm['facet']} "
            f"rate={alarm['rate']:.3f} threshold={alarm['threshold']:.3f}",
            file=sys.stderr,
        )
    if refresh is not None and refresh.digest is not None:
        print(
            json.dumps(
                {
                    "digest_id": refresh.digest.id,
                    "period_end": refresh.digest.period_end.isoformat(),
                    "mining": refresh.mining.result.counts if refresh.mining.result else None,
                    "mining_error": type(refresh.mining.error).__name__
                    if refresh.mining.error
                    else None,
                    "alert_status": refresh.mining.alert_status,
                }
            )
        )
    elif getattr(args, "digest", False):
        from rumen.jobs import run_digest_with_store

        now = datetime.now(UTC)
        digest = run_digest_with_store(
            store,
            llm_command=cfg.llm_command,
            period_start=now - timedelta(days=args.digest_period_days),
            period_end=now,
            top_n=cfg.digest_top_n,
            section_map=cfg.digest_section_map,
            local_polish=args.local_polish,
            local_model_id=(cfg.local_llm_by_host.get(cfg.ai_host) or {}).get("model_id"),
        )
        _append_backlog_candidate_references(store, digest)
        print(json.dumps({"digest_id": digest.id, "period_end": digest.period_end.isoformat()}))
    return result.exit_code


def _cmd_backlog(
    args,
    store: CurationStore,
    *,
    config: PipelineConfig | None = None,
    notification_channel_resolver: NotificationChannelResolver | None = None,
) -> int:
    if args.backlog_command == "mine":
        if not args.config:
            print(
                "error: --config (or RUMEN_CONFIG) is required for `rumen backlog mine`",
                file=sys.stderr,
            )
            return 1
        from rumen.config import load_config
        from rumen.jobs import run_backlog_mining

        config = load_config(args.config)
        channel, channel_setup_error = _resolve_notification_channel(notification_channel_resolver)
        result = run_backlog_mining(
            store,
            config=config,
            channel=channel,
            channel_setup_error=channel_setup_error,
        )
        print(
            json.dumps(
                {
                    "mining": result.result.counts if result.result else None,
                    "error": type(result.error).__name__ if result.error else None,
                    "alert_status": result.alert_status,
                }
            )
        )
        return 0 if result.error is None else 1

    from rumen.backlog_mining.promotion import PromotionExecutor
    from rumen.backlog_mining.repository import CandidateRepositoryError
    from rumen.backlog_mining.review import CandidateRenderError

    reviewing = args.backlog_command == "review"
    try:
        if args.backlog_command == "auto-review":
            from rumen.backlog_mining.auto_review import auto_review
            from rumen.config import PipelineConfig, load_config

            if config is None:
                config = load_config(args.config) if args.config else PipelineConfig()
            print(json.dumps(auto_review(store, config), indent=2))
            return 0
        if args.backlog_command == "release":
            with store.backlog_review() as review:
                output = PromotionExecutor(review).release(
                    args.store_directory,
                    candidate_id=args.candidate,
                    existing_task=args.existing_task,
                    dry_run=args.dry_run,
                    actor=args.actor,
                    rationale=args.rationale,
                )
            print(json.dumps(output, indent=2))
            return 0
        with store.backlog_review(write=reviewing, commit_on_promotion_error=reviewing) as review:
            if args.backlog_command == "show":
                print(
                    json.dumps(
                        review.backlog_candidate_review(args.candidate), indent=2, default=str
                    )
                )
                return 0
            if args.backlog_command == "list":
                candidates = review.list_backlog_candidates(state=args.state, include_drafts=True)
                print(json.dumps(candidates, indent=2, default=str))
                return 0
            if not reviewing:
                return 2
            output = _backlog_review_output(args, review)
        print(json.dumps(output, indent=2))
        return 0
    except (CandidateRepositoryError, CandidateRenderError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _backlog_review_output(args, store: CurationStore) -> dict[str, object]:
    from rumen.backlog_mining.projection import build_cc_task_plan
    from rumen.backlog_mining.promotion import PromotionExecutor, PromotionRequest
    from rumen.config import load_config

    candidate = store.backlog_review_target(args.candidate)
    creation_requested = args.create_cc_task
    config = None
    if creation_requested:
        if not args.config:
            raise ValueError(
                "--config (or RUMEN_CONFIG) is required for `rumen backlog review --create-cc-task`"
            )
        config = load_config(args.config)
        if not args.cc_session:
            raise ValueError("--cc-session is required when requesting a CC-task plan")
    frame = store.record_backlog_disposition(
        args.candidate,
        action=args.action,
        actor=args.actor,
        rationale=args.rationale,
        payload={
            "cc_task_creation_requested": creation_requested,
            "cc_session": args.cc_session if creation_requested else None,
        },
    )
    output: dict[str, object] = {
        "frame_id": frame.frame_id,
        "candidate_id": candidate.id,
        "action": frame.action,
    }
    if args.promote_as:
        assert frame.candidate_id is not None
        promotion = PromotionRequest(
            primitive=args.promote_as,
            actor=args.actor,
            existing_task=args.existing_task,
            operation_id=args.operation_id,
            body_file=args.body_file,
            task_status=args.task_status,
            reason=args.reason,
            new_task_title=args.new_task_title,
            new_task_description_file=args.new_task_description_file,
            new_task_priority=args.new_task_priority,
            new_task_status=args.new_task_status,
            epic_title=args.epic_title,
            epic_description_file=args.epic_description_file,
            epic_priority=args.epic_priority,
            epic_status=args.epic_status,
            approved_plan=args.approved_plan,
            confirm_plan=args.confirm_plan,
        )
        output["promotion"] = PromotionExecutor(store).promote(frame.candidate_id, promotion)
    if config is not None:
        draft = store.render_backlog_candidate(candidate.id)
        output["cc_task_plan"] = build_cc_task_plan(
            store.backlog_review_target(str(candidate.id)),
            draft,
            enabled=config.cc_task_creation.enabled,
            requested_session=args.cc_session,
            invoking_session=os.environ.get("RUMEN_CC_SESSION", ""),
        )
    return output


def _digest_period(args: argparse.Namespace, *, weekly: bool = False) -> tuple[datetime, datetime]:
    now = datetime.now(UTC)
    if args.week_of or (weekly and not (args.period_start or args.period_end)):
        if args.week_of and (args.period_start or args.period_end):
            raise ValueError("choose a week or an explicit period")
        day = date.fromisoformat(args.week_of) if args.week_of else now.date()
        monday = day - timedelta(days=day.weekday())
        period_end = datetime(monday.year, monday.month, monday.day, tzinfo=UTC)
    else:
        period_end = datetime.fromisoformat(args.period_end) if args.period_end else now
    period_start = (
        datetime.fromisoformat(args.period_start)
        if args.period_start
        else period_end - timedelta(days=7)
    )
    return period_start, period_end


def _cmd_digest(args, store: CurationStore) -> int:
    from rumen.config import load_config
    from rumen.jobs import run_digest_with_store

    if not args.config:
        print("error: --config (or RUMEN_CONFIG) is required for `rumen digest`", file=sys.stderr)
        return 1
    cfg = load_config(args.config)
    abstractive = getattr(args, "abstractive", False)
    if abstractive and cfg.llm_command is None:
        print("error: --abstractive requested but config has no llm_command", file=sys.stderr)
        return 1
    try:
        period_start, period_end = _digest_period(args)
    except ValueError:
        print("Invalid digest period.", file=sys.stderr)
        return 1
    digest = run_digest_with_store(
        store,
        llm_command=cfg.llm_command,
        period_start=period_start,
        period_end=period_end,
        top_n=cfg.digest_top_n,
        force=args.force,
        extractive=not abstractive,
        section_map=cfg.digest_section_map,
        local_polish=args.local_polish,
        local_model_id=(cfg.local_llm_by_host.get(cfg.ai_host) or {}).get("model_id"),
    )
    _append_backlog_candidate_references(store, digest)
    print(json.dumps({"digest_id": digest.id, "period_end": digest.period_end.isoformat()}))
    return 0


def _cmd_digest_send(args: argparse.Namespace, store: CurationStore | None = None) -> int:
    from rumen.config import PipelineConfig, load_config, migration_target_identity
    from rumen.db.migrate import prepare_runtime_store
    from rumen.digest_delivery import send_digest
    from rumen.storage import open_store

    try:
        config = load_config(args.config) if args.config else PipelineConfig()
    except Exception:
        print("Digest email configuration could not be loaded.", file=sys.stderr)
        return 1
    if not config.digest_email.recipient or not config.digest_email.sender:
        print("Digest email suppressed.")
        return 0
    try:
        bounds = _digest_period(args, weekly=True)
        period_start, period_end = [
            bound.astimezone(UTC) if bound.tzinfo is not None else bound.replace(tzinfo=UTC)
            for bound in bounds
        ]
        if period_start >= period_end or (args.period_start and not args.period_end):
            raise ValueError("invalid digest bounds")
    except (OverflowError, ValueError):
        print("Invalid digest period.", file=sys.stderr)
        return 1
    try:
        if store is None:
            store = open_store(config)
            prepare_runtime_store(
                store, backlog_target_identity=migration_target_identity(args.config)
            )
        status, message = send_digest(store, config.digest_email, period_start, period_end)
    except Exception:
        print("Digest edition could not be processed.", file=sys.stderr)
        return 1
    print(message, file=sys.stderr if status else sys.stdout)
    return status


def _append_backlog_candidate_references(store: CurationStore, digest: StoredDigest) -> None:
    from rumen.digest import append_backlog_candidate_review_references

    fingerprints = store.digest_candidate_fingerprints(digest.id)
    markdown = append_backlog_candidate_review_references(
        digest.content_markdown,
        [{"fingerprint": fingerprint} for fingerprint in fingerprints],
    )
    store.save_digest_markdown(digest.id, markdown if markdown != digest.content_markdown else None)


def _cmd_fit_classifier(args, store: CurationStore) -> int:
    from rumen.classifier.fit import fit_from_store, save_classifier
    from rumen.config import load_config

    if not args.config:
        print(
            "error: --config (or RUMEN_CONFIG) is required for `rumen fit-classifier`",
            file=sys.stderr,
        )
        return 1
    cfg = load_config(args.config)
    out = args.out or cfg.classifier_path
    if not out:
        print(
            "error: no artifact path — set classifier_path in config or pass --out", file=sys.stderr
        )
        return 1
    from rumen.embeddings import resolve_tier1_embedder

    try:
        reports = fit_from_store(
            store,
            provider=resolve_tier1_embedder(cfg.tier1_embedder),
            facets=args.facet,
            path_consistency_floor=cfg.tau_class,
            seed_existing=args.seed_existing,
            provisional_gold_path=args.gold_file,
            teacher_file=args.teacher_file,
            model=args.model,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    save_classifier(reports, out)
    print(
        json.dumps(
            {
                "path": out,
                "facets": {
                    facet: {
                        "n_bootstrap": report.n_bootstrap,
                        "n_after_gate": report.n_after_gate,
                        "n_excluded": report.n_excluded,
                        "tier1_eligible": report.tier1_eligible,
                        "gold_precision": report.gold_evaluation.precision,
                        "gold_recall": report.gold_evaluation.recall,
                    }
                    for facet, report in reports.items()
                },
            },
            indent=2,
        )
    )
    return 0


def _cmd_gold_sample(args, store: CurationStore) -> int:
    from rumen.taxonomy.hmc.gold_sample import sample_adjudication_from_store

    sample = sample_adjudication_from_store(
        store, facet=args.facet, count=args.count, seed=args.seed
    )
    Path(args.out).write_text(json.dumps(sample, indent=2))
    print(json.dumps({"out": args.out, "items": len(sample["items"])}))
    return 0


def _cmd_teacher_pass(args, store: CurationStore) -> int:
    from rumen.config import load_config
    from rumen.taxonomy.bootstrap.llm_teacher import write_teacher_labels
    from rumen.taxonomy.hmc.gold_eval import gold_examples_from_store
    from rumen.taxonomy.hmc.gold_sample import sample_adjudication_from_store

    if not args.config:
        print(
            "error: --config (or RUMEN_CONFIG) is required for `rumen teacher-pass`",
            file=sys.stderr,
        )
        return 1
    llm_command = load_config(args.config).llm_command
    if llm_command is None:
        print("error: no llm_command configured", file=sys.stderr)
        return 1
    gold = gold_examples_from_store(store, facet=args.facet, provisional_path=args.gold_file)
    sample = sample_adjudication_from_store(
        store,
        facet=args.facet,
        count=args.count,
        seed=args.seed,
        exclude_items=frozenset(e.item_key for e in gold if e.item_key is not None),
    )
    items = store.offline_feed_items([row["item_id"] for row in sample["items"]])
    stored_concepts = store.offline_facet_concepts(args.facet, ordered=True)
    written = write_teacher_labels(
        [item for item in items if item is not None],
        llm_command,
        args.out,
        concepts=stored_concepts,
        facet=args.facet,
        workers=args.workers,
    )
    print(json.dumps({"out": args.out, "sampled": len(items), "written": written}))
    return 0


def _cmd_titles_generate(args, store: CurationStore, *, config: PipelineConfig | None) -> int:
    from dataclasses import asdict

    from rumen.config import PipelineConfig, load_config
    from rumen.jobs import run_titles_generate_with_store

    if config is None:
        config = load_config(args.config) if args.config else PipelineConfig()
    print(json.dumps(asdict(run_titles_generate_with_store(store, config))))
    return 0


def _cmd_taxonomy_audit(args, store: CurationStore) -> int:
    import uuid

    from rumen.config import load_config
    from rumen.jobs import run_taxonomy_audit_with_store

    if not args.config:
        print(
            "error: --config (or RUMEN_CONFIG) is required for `rumen taxonomy-audit`",
            file=sys.stderr,
        )
        return 1
    cfg = load_config(args.config)
    if args.rollback_revision is not None:
        try:
            revision = store.rollback_taxonomy_revision(
                args.rollback_revision,
                audit_run_id=f"rollback-{uuid.uuid4()}",
            )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(revision))
        return 0
    result = run_taxonomy_audit_with_store(
        store,
        llm_command=cfg.llm_command,
        crowded_item_threshold=cfg.taxonomy_audit_crowded_item_threshold,
        sparse_item_threshold=cfg.taxonomy_audit_sparse_item_threshold,
        duplicate_similarity_threshold=cfg.taxonomy_audit_duplicate_similarity_threshold,
    )
    print(
        json.dumps(
            {
                "audit_run_id": result.audit_run_id,
                "detected": result.detected,
                "applied_revision_ids": result.applied_revision_ids,
                "skipped": result.skipped,
            }
        )
    )
    return result.exit_code


def _cmd_capture(args: argparse.Namespace) -> int:
    from sqlalchemy import create_engine

    from rumen.capture.cli import request_from_namespace
    from rumen.capture.models import CaptureError
    from rumen.capture.service import BdTaskStoreAdapter, BeadsCurateAdapter, CaptureService

    dsn = getattr(args, "db_dsn", None)
    if not dsn:
        sys.stderr.write(
            json.dumps({"error": "bad_request", "message": "capture requires --db-dsn"}) + "\n"
        )
        return 2
    beads_dir = Path(args.beads_dir)
    service = CaptureService(
        create_engine(dsn),
        curation=BeadsCurateAdapter(beads_dir),
        task_store=BdTaskStoreAdapter(beads_dir),
        expected_store=getattr(args, "store_name", None),
    )
    try:
        request = request_from_namespace(args)
        response = service.capture(request)
    except CaptureError as exc:
        sys.stderr.write(json.dumps({"error": exc.code, "message": exc.message}) + "\n")
        return 2
    sys.stdout.write(json.dumps(response.to_dict(), sort_keys=True) + "\n")
    return 0


def _cmd_export_evidence(args: argparse.Namespace, scrubber: Scrubber | None) -> int:
    from rumen.config import PipelineConfig, load_config
    from rumen.db.engine import read_only_engine
    from rumen.evidence_export import EvidenceExportError, export_evidence, load_default_scrubber
    from rumen.storage import preflight_storage, resolve_database_dsn

    extracted_at = datetime.now(UTC).isoformat()
    try:
        if scrubber is None:
            scrubber = load_default_scrubber()
        config = load_config(args.config) if args.config else PipelineConfig()
        preflight_storage(config)
        with read_only_engine(resolve_database_dsn(config)) as engine, Session(engine) as session:
            written = export_evidence(session, args.out, scrubber, extracted_at=extracted_at)
    except EvidenceExportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception:
        print("error: evidence export failed", file=sys.stderr)
        return 1
    noun = "record" if written == 1 else "records"
    print(f"Exported {written} evidence {noun}.")
    return 0


def main(
    argv: list[str] | None = None,
    *,
    notification_channel_resolver: NotificationChannelResolver | None = None,
    scrubber: Scrubber | None = None,
) -> int:
    import logging

    from rumen.config import (
        BacklogAutoReviewConfigError,
        PipelineConfig,
        load_config,
        migration_target_identity,
    )
    from rumen.db.migrate import prepare_runtime_store
    from rumen.storage import open_store

    module_name = f"{__package__}._operator_cli"
    try:
        register = import_module(module_name).add_parser
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
        register = None
    args = sources_api_cli.parse_args(_build_parser(register), argv)
    if handler := getattr(args, "_operator_handler", None):
        return handler(args)
    if args.group == "sources-api":
        return sources_api_cli.run(args)
    if args.group == "capture":
        return _cmd_capture(args)
    if args.group == "export-evidence":
        return _cmd_export_evidence(args, scrubber)
    logging.basicConfig(
        level=os.environ.get("RUMEN_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    if args.group == "digest-send":
        return _cmd_digest_send(args)
    config_path = getattr(args, "config", os.environ.get("RUMEN_CONFIG"))
    try:
        config = load_config(config_path) if config_path else PipelineConfig()
    except (OSError, TypeError, ValueError) as exc:
        if args.group != "backlog" or args.backlog_command != "auto-review":
            raise
        reason = str(exc) if isinstance(exc, BacklogAutoReviewConfigError) else type(exc).__name__
        print(f"error: invalid backlog auto-review configuration ({reason})", file=sys.stderr)
        return os.EX_CONFIG
    if args.group == "web":
        from rumen.web import WebStartupError, start_server

        try:
            start_server(config, host=args.host, port=args.port)
        except WebStartupError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        return 0
    target_identity = migration_target_identity(config_path) if config_path else None
    store = open_store(config)
    prepare_runtime_store(store, backlog_target_identity=target_identity)
    if args.group == "backlog" and args.backlog_command == "auto-review":
        return _run_parsed(args, store, config=config)
    with store.feed_surface() as scoped_store:
        return _run_parsed(
            args,
            scoped_store,
            config=config,
            notification_channel_resolver=notification_channel_resolver,
        )


if __name__ == "__main__":
    raise SystemExit(main())

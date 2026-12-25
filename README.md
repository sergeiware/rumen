# rumen

![Python](https://img.shields.io/badge/python-3.11+-blue)

Rumen collects saved items and feeds, classifies and deduplicates them, and ranks
them into digests. Browse the results in the web dashboard, query them from the
CLI, or enable the read-only Sources API for REST and MCP clients. Optional backlog
mining turns source evidence into proposals. Reviewers can explicitly promote
approved work into [Beads](https://github.com/steveyegge/beads) tasks. Rumen owns
its SQLAlchemy storage and runs with SQLite or Postgres.

## Contents

- [What it does](#what-it-does), [component map](#component-map),
  [sources API and MCP search](#sources-api-and-mcp-search),
  [scheduled bookmarks pull](#scheduled-bookmarks-pull)
- [Backlog mining](#from-digests-to-enhancement-tasks), [roadmap](#roadmap)
- [Prerequisites](#prerequisites), [installation](#installation),
  [SQLite quick start](#quick-start-sqlite), [web interface](#web-interface), [CLI](#cli)
- [Configuration](#configuration-databases-and-adapters), [adapters](#adapters),
  [configuration reference](docs/configuration.md),
  [environment reference](docs/environment.md)
- [Project layout](#project-layout), [data model](docs/data-model.md),
  [extending Rumen](docs/extending.md), [tests](#tests)
- [Limitations](#limitations), [security](#security), [contributing](#contributing),
  [provenance](#provenance), [license](#license)

## What it does

`rumen run` ingests through ranking. Add `--digest` to generate a digest in the
same run, or use `rumen digest` separately. Every source is opt-in.

```mermaid
flowchart TD
    ingest["Ingest: normalize and store source items"]
    classify["Classify: rules, fitted facets, optional LLM"]
    keywords["Keyword-tag: inclusion and suppression"]
    group["Group: stable identity, then near duplicates"]
    rank["Rank: interests, recency and diversity"]
    digest["Digest: select ranked topics for the period"]
    dropped[("Drop audit")]
    ingest --> classify --> keywords --> group --> rank
    rank -->|"Separate or requested job"| digest
    classify -->|"Out of scope"| dropped
    keywords -->|"Excluded or suppressed"| dropped
```

Ingestion records progress per source. A failed fetch leaves the last completed
cursor in place. The keyword stage records case-insensitive substring matches
and drop reasons. X bookmarks and Likes bypass the inclusion requirement, and
suppression applies to every source. Grouping checks identifiers and canonical
URLs before comparing embeddings. Ratings update the interest profile used by
later rankings. The default digest uses extractive summaries.

## Component map

```mermaid
flowchart TD
    subgraph inputs["Source input"]
        adapters["adapters + ingest"]
        caches["podcasts + paperpile"]
        connectors["Browser connectors"]
        caches -->|"Publish local caches"| adapters
        connectors -->|"Publish snapshots"| adapters
    end
    subgraph processing["Curation"]
        jobs["jobs + config"]
        stages["classifier, keyword_filter,<br/>grouping, ranking, digest"]
        taxonomy["taxonomy"]
        models["embeddings + llm"]
        lifecycle["source_maintenance + YouTube and Reddit lifecycle"]
        jobs -->|"Run stages"| stages
        taxonomy -->|"Defines facets and labels"| stages
        models -->|"Supply vectors and model calls"| stages
        jobs -->|"Run source maintenance"| lifecycle
    end
    store[("storage + models + db")]
    subgraph interfaces["Readers and reviewers"]
        local["cli + web + views + mcp_tools"]
        api["sources_api"]
        backlog["backlog_mining"]
        export["evidence_export"]
    end
    jobs -->|"Runs ingestion"| adapters
    adapters -->|"Persist normalized items"| store
    stages -->|"Read and update curation state"| store
    lifecycle -->|"Reconcile source changes"| store
    local -->|"Read and manage curation"| store
    api -->|"Reads selected columns"| store
    backlog -->|"Reads evidence and stores reviews"| store
    export -->|"Reads selected evidence"| store
```

| Area | Responsibility |
| --- | --- |
| Source lifecycle | Append adapters track ingestion progress. Mutable sources can reconcile edits and removals. YouTube maintenance tracks playlist membership, metadata and optional captions. Reddit retention handles expiry and explicit confirmed purge. |
| Taxonomy and models | SKOS concepts define facets. Donor crosswalks, human corrections, fit and evaluation tools, and taxonomy audits maintain the labels. Embeddings use a local semantic model when installed, with a hashing fallback. LLM calls use configurable subprocess commands. |
| Storage and health | SQLAlchemy models and Alembic migrations support SQLite and Postgres. Storage operations track ingest and maintenance runs, drops, grouping decisions, ratings and digests. Health commands report freshness and failures. |
| Local interfaces | The CLI, web dashboard, and [Python MCP tool functions](src/rumen/mcp_tools.py) expose stored results. The Python functions include rating and classification-correction writes for trusted callers. |
| Read-only sharing | The Sources API filters item, source and digest responses. The evidence-export API produces scrubbed JSONL when its Python caller supplies a scrubber. |
| Backlog mining | Candidate generation uses curated evidence, a target and a task template. Review records decisions. Explicit promotion hands approved work to Beads. |

## Sources API and MCP search

Install `uv sync --locked --extra sources-api` for the service and its search
clients. `rumen sources-api serve` exposes REST and streamable HTTP MCP through
one app. TCP data requests require an allowlisted ingress identity. An optional
owner-only Unix socket verifies the connecting process's user ID. The service
requires a private protected-identity file and filters selected fields, whole
records, responses and logs.

```mermaid
flowchart TD
    cli["rumen sources-api search"]
    stdio["rumen sources-api search-mcp<br/>One stdio tool: search"]
    mcp["HTTP MCP client"]
    rest["REST client"]
    client["Shared search client"]
    access["Loopback TCP via trusted ingress<br/>or same-user Unix socket"]
    routes["REST routes /v1/*"]
    tools["HTTP MCP /mcp"]
    reader["Shared reader and output filters"]
    db[("Curation database")]
    cli --> client
    stdio --> client
    client -->|"GET /v1/items over socket or HTTPS"| access
    rest -->|"Calls REST"| access
    mcp -->|"Calls MCP"| access
    access --> routes
    access --> tools
    routes --> reader
    tools --> reader
    reader -->|"Reads allowlisted columns"| db
```

| HTTP MCP tool | REST route | Result |
| --- | --- | --- |
| `search_items` | `GET /v1/items` | Newest-first page, with text, source and time filters and an optional next cursor |
| `get_item` | `GET /v1/items/{id}` | One visible item |
| `list_sources` | `GET /v1/sources` | Visible source catalogue |
| `get_digest` | `GET /v1/digests/latest` or `GET /v1/digests/{id}` | Visible digest entries |

For search options, run `rumen sources-api search --help`. The CLI and the single
stdio `search` tool reuse the REST search route. The serving process owns database
access. See [dependency settings](pyproject.toml) and the
[Sources API package](src/rumen/sources_api/__init__.py).

## Scheduled bookmarks pull

In a configured deployment, an external scheduler triggers the operations
wrapper. The bookmark step uses the external `ft sync` command to update a local
SQLite cache. The curation entry point reads whichever bookmark cache the source
configuration selects. The wrapper logs a warning and still starts curation if
its bookmark step fails.

```mermaid
flowchart TD
    scheduler["External scheduler"] --> wrapper["Operations wrapper"]
    wrapper --> sync["Bookmarks wrapper and ft sync"]
    sync -->|"Updates on success"| cache[("Local bookmarks cache")]
    sync -->|"Curation starts after success or failure"| run["Curation entry point"]
    cache -->|"Configured adapter reads cache"| run
    run --> pipeline["Ingest through rank"]
```

The bookmark wrapper can refresh its browser session and retry through the
refresh helper when authorization fails. The bookmark adapter also checks cache
freshness. Chrome bookmarks and Chrome Reading List use their own inputs and do
not use this pull.

## From digests to enhancement tasks

Use rumen to turn relevant releases, research, tools and techniques into proposed
improvements to a repository, harness or workflow, including rumen itself. Mining
combines ranked source evidence and available digest context with a configured
target and task template. Relevance alone is not enough: the actionability judge
must support a concrete proposal with evidence, or abstain.

The implemented [backlog-mining subsystem](src/rumen/backlog_mining/__init__.py) supports:

| Capability | What it provides |
| --- | --- |
| Evidence-backed drafts | Source excerpts, URLs, digest context and recorded target/template identities, with structured validation and a separately executed evaluator before admission. |
| Backlog curation | Freshness and duplicate gates, read-only open and closed task inventory, evidence accumulation for existing candidates, and explicit review of closed-task matches. |
| Review and revision | Candidate lifecycle APIs for acceptance, edits, merging, deferral, rejection and knowledge-only retention; append-only disposition history and reversible candidate-state changes. |
| Connected evidence | Source claims, configured context and model inferences shown separately, plus candidate-attributed evidence across proposals about the same topic entity. |
| Explicit task promotion | CLI actions to create a task, relate new work to an existing task, group work under a shared epic, update selected work or change its status, with task links and operation receipts. |

This supports a **self-improving repository feedback loop**: curate knowledge,
propose enhancements, review and prioritize the work, implement it through your
chosen human or coding-agent workflow, then let later mining consider the updated
task inventory and newly ingested evidence. The engine supplies the evidence,
review history and task handoff; it does not autonomously modify, test or merge
repository code.

Solid arrows below are implemented engine and task-store interactions. Dashed
arrows are external development steps, not an autonomous execution service bundled
with rumen.

```mermaid
flowchart TD
    subgraph engine["rumen: curation and opt-in mining"]
        sources["Configured sources"] --> pipeline["Curate source evidence"]
        pipeline --> digests["Digests"]
        pipeline --> views["Saved views"]
        pipeline --> mining["Opt-in candidate mining"]
        digests -->|"Optional context"| mining
        mining --> review["Candidate review"]
        review -->|"Reviewer approval"| promotion["Create or update tasks"]
        review -->|"No task promotion"| knowledge["Retain, defer or reject"]
    end
    promotion --> backlog["Beads backlog"]
    backlog -->|"Read-only task inventory"| mining
    backlog -.-> development["External coding, tests and review"]
    development -.->|"Record outcomes"| backlog
```

Mining and accepting a candidate do not by themselves write to Beads. Only an
explicit promotion action crosses that boundary. A task classified as implemented
keeps its content and completion status; further work must be a new task, which
may be explicitly related or grouped under a shared epic. A disabled-by-default
session projection can also return an approved
task plan, but execution belongs to the invoking session.

Post-pipeline mining is disabled by default (`backlog_mining_enabled: false`);
`rumen backlog mine` is the explicit standalone entry point. Configure eligible
sources, target/template mappings, a trusted actionability command and access to
the intended Beads repository through `bd`. The bundled reader and promoter use
that external CLI; a task-store identity is not automatic directory or remote-store
routing. Unavailable or unsupported judging abstains, and mining failures are
recorded separately without undoing completed curation. See the
[backlog settings](docs/configuration.md#optional-backlog-controls),
[review API](src/rumen/backlog_mining/review.py) and
[promotion boundary](src/rumen/backlog_mining/promotion.py).

## Roadmap

This is a loose view of current capabilities and proposed directions, not release
commitments or dates. Priorities may change as curation and candidate quality are
evaluated.

| Horizon | Focus | Scope |
| --- | --- | --- |
| Current | Core curation | Opt-in adapters, faceted classification, cross-source deduplication, personalized ranking, and periodic digests, with SQLite/Postgres storage, saved views, ratings, and classification corrections. |
| Current | Digest-to-backlog feedback | Evidence-backed candidate mining, existing-task checks, backlog review and revision, cross-candidate evidence, and explicit Beads promotion. Coding and deployment remain outside the engine. |
| Current | Browsing and search | Web dashboard for items, saved views, digests, feedback and backlog review. Read-only Sources API with REST and MCP search. |
| Next (proposed) | Duplicate review | Interactive duplicate review built on the existing merge and unmerge APIs. |
| Next (proposed) | Metadata sources | Opt-in security-advisory and scholarly-metadata adapters with stable identifiers, incremental updates, and documented access and reuse requirements. |
| Later (exploratory) | Broader improvement-loop integrations | More convenient development-workflow handoffs and outcome feedback, evaluated against explicit quality and approval boundaries rather than assumed autonomous code changes. |
| Later (exploratory) | Adaptive relevance | Multiple interest profiles and diagnostics for profile drift and digest diversity; evaluate feedback-driven classifier and deduplication tuning against explicit quality checks. |

## Prerequisites

- Python 3.11 or later
- [uv](https://docs.astral.sh/uv/) (required)
- A SQLite file for a local trial, or a reachable Postgres database

## Installation

Run these commands from your checkout. On Windows use the virtual environment's
activation command for your shell.

```bash
uv sync --locked
source .venv/bin/activate
rumen --help
```

`uv sync --locked` creates `.venv` and installs the checkout in editable mode. Use
`uv sync --locked --no-editable` for a regular installation from the checkout.
Install only the optional features you need. For the development checks, taxonomy
APIs, RSS and Reddit support:

```bash
uv sync --locked --extra dev --extra taxonomy --extra feeds --extra reddit
```

`uv sync` makes the environment match the extras named, so name all wanted extras
in one command.

| Extra | Enables |
| --- | --- |
| `dev` | pytest, pytest-xdist, pinned Ruff checks and web test dependencies |
| `taxonomy` | RDF/SKOS loading, validation and materialization with rdflib and skosify |
| `feeds` | RSS/Atom adapter parsing with feedparser |
| `reddit` | Subreddit API adapter with PRAW; saved-items cache reading needs no extra |
| `embeddings` | SentenceTransformer semantic embeddings; heavy model dependencies and first-use model download |
| `hmc-fit` | Optional cleanlab quality checks for hierarchical classifier fitting |
| `local-llm` | Empty discoverability extra; install and configure the external Ollama runtime separately |
| `web` | Dashboard for run status, items, digests, saved views, keywords and backlog review |
| `sources-api` | Read-only REST and HTTP MCP service, CLI search and stdio MCP search |
| `youtube-transcripts` | Opt-in unofficial caption enrichment; official playlist discovery needs no extra |

Weak-supervision bootstrap is deferred from this release because Snorkel has
unresolved security advisories with no fixed release. It is neither declared nor
loaded, even if installed separately. Its former API entry points raise a clear
unavailable-feature error. Use curated labels or the independent
`rumen.taxonomy.bootstrap.llm_teacher.run_teacher_pass` API instead. Restoration
requires a fixed dependency and a fresh security review.

Taxonomy imports accept local files, inline RDF, and JSON-LD with embedded
contexts. URL sources and remote JSON-LD contexts (including `@import`) are
refused before network access. Download documents separately and embed their
contexts before importing.

## Quick start: SQLite

After installation, run this from the repository root with its
virtual environment active. It creates an explicit local database and runs with
no sources. CLI startup applies migrations. No credentials or LLM are needed.

```bash
export RUMEN_DB_DSN='sqlite:///rumen.db'
cp config.example.json config.local.json
rumen run --config config.local.json
rumen feed status
rumen feed items --source rss_atom:example --limit 20
rumen digest --config config.local.json
rumen feed digest
```

An empty source list produces no ingestion rows or digest content. Add a source
using the [tested template merge](docs/configuration.md), replace
its placeholders and run again. Rumen never chooses SQLite implicitly. Set
`RUMEN_DB_DSN` or `database.dsn`; the environment takes precedence.

### Run exit codes

| Exit code | Meaning |
| --- | --- |
| `0` | The pipeline completed and at least one source ingested successfully, or there were no sources to ingest. A source that completes with zero new items counts as successful. |
| `1` | A permanent pipeline failure occurred, or every source failed and at least one failure was permanent. |
| `75` | The run failed and all failures that determined the exit code were transient. The scheduler can redeliver it. |

The run summary lists failed ingests in `failed_sources` and emits a warning
for each on stderr. Use `rumen feed status` for the recorded failure and
`rumen feed health` for each source's latest run status and freshness.

## Web interface

```bash
uv sync --locked --extra web
RUMEN_DB_DSN=sqlite:///rumen.db uv run --no-sync rumen web
```

Open <http://127.0.0.1:8000/> to see recent ingestion and maintenance runs and
saved-view filter warnings. The page uses the same data as `rumen feed status`.
Open **Items** to browse up to 100 matches, filter by saved view, category, source,
or text, and sort by date, relevance score, or source. Grouped items can be rated
inline using the same feedback as `rumen feed rate`.
Open **Saved views** to switch between saved feed filters. The marked default opens
first, or all items appear when no default is marked. Open **Digest** for the latest
generated digest, with sections you can expand as needed.
Open **Keywords** to add, edit, or remove inclusion and suppression keywords used by
the pipeline. Open **Manage views** to create a saved view with optional category and
source filters, rename an existing view, or delete it. Saved views are shared with
`rumen feed items --view` and the MCP item query.
Open **Backlog** to browse candidates and filter by state, for example with
`/backlog?state=draft`. Select a candidate ID to review its evidence, disposition
history, task links, and recommendations. These pages share their data with
`rumen backlog list` and `rumen backlog show`.

Backlog review controls require `web.auth_token` and a loopback bind. Enter the
configured authorization value in the review panel to authorize same-origin
preview and confirmation requests. A confirmed review records the disposition as
`web` with a timestamp. To file a task, explicitly choose **Create task** or
**Promote as a related task** and provide the existing task's `store:key` for the
latter. The preview shows the task before you confirm. New tasks are unassigned,
P3, and labelled `source:backlog-mining`, with the candidate ID in the description.
Repeated confirmation cannot file a second task for the same candidate.

Use `--host` or `--port` to override the default address. Pass `--config` or set
`RUMEN_CONFIG` to use your pipeline configuration.

For a non-loopback bind, set `web.auth_token` in your private JSON configuration.
When configured, clients authenticate each request with HTTP Bearer
authentication. Serve remote clients over HTTPS through a reverse proxy.

## Configuration, databases, and adapters

[Configuration](docs/configuration.md) lists every loader setting, default,
validation rule and template-merge procedure. [Environment](docs/environment.md)
covers credentials, database connection controls, logging and `AI_HOST` routing.
Templates are JSON fragments with source entries, not files to copy verbatim over
your whole config. Credentials are supplied through named environment variables.

For Postgres, set `RUMEN_DB_DSN` to your connection URL, optionally set
`RUMEN_DB_SCHEMA` for schema isolation, then use the same CLI commands. Only the
SQLAlchemy storage backend is supported. An unreachable database raises an error;
it does not fall back to SQLite.

## Adapters

Every source is opt-in. Cache readers require existing compatible upstream data.
The disabled templates need additional settings before enabling. See
[source settings](docs/configuration.md).

| Source type | Input | Template | Extra |
| --- | --- | --- | --- |
| `bookmarks` | Local bookmark cache | [bookmarks](config/templates/bookmarks.json) | Base |
| `chrome_bookmarks` | Local browser bookmarks JSON | [chrome_bookmarks](config/templates/chrome_bookmarks.json) | Base |
| `chrome_reading_list` | Local connector snapshot; disabled template | [chrome_reading_list](config/templates/chrome_reading_list.json) | Base cache reader; browser setup is separate |
| `github_releases` | Repository release Atom feed | [github_releases](config/templates/github_releases.json) | Base |
| `github_repository` | Repository metadata API | [github_repository](config/templates/github_repository.json) | Base |
| `github_stars` | Authenticated user's stars | [github_stars](config/templates/github_stars.json) | Base |
| `github_stars_list` | Named star list | [github_stars_list](config/templates/github_stars_list.json) | Base |
| `hacker_news` | Search queries | [hacker_news](config/templates/hacker_news.json) | Base |
| `hf_daily_papers` | Daily paper listings | [hf_daily_papers](config/templates/hf_daily_papers.json) | Base |
| `npm_registry` | Package registry releases | [npm_registry](config/templates/npm_registry.json) | Base |
| `paperpile` | Existing local library cache | [paperpile](config/templates/paperpile.json) | Base |
| `reddit_saved` | Existing saved-items cache | [reddit_saved](config/templates/reddit_saved.json) | Base |
| `reddit_upvoted` | Existing upvoted-items cache (same cache DB as saved) | [reddit_upvoted](config/templates/reddit_upvoted.json) | Base |
| `reddit_subreddits` | Subreddit API; disabled template | [reddit_subreddits](config/templates/reddit_subreddits.json) | `reddit` |
| `rss_atom` | Public HTTPS RSS/Atom feed | [rss_atom](config/templates/rss_atom.json) | `feeds` |
| `spotify_podcasts` | Existing local podcast cache | [spotify_podcasts](config/templates/spotify_podcasts.json) | Base |
| `youtube_playlist` | Official playlist API | [youtube_playlist](config/templates/youtube_playlist.json) | Base; `youtube-transcripts` for optional captions |

Another package can add a source type. It names a callable under the entry point group
`rumen.source_adapters`. The name of the entry point is the source type. The callable takes
the source's JSON object and returns an adapter as defined in `rumen.adapters.base`.

## CLI

`rumen --help` lists commands; each command accepts `--help`. The main public
operations are `run` (ingest through ranking), `digest` (generate), and `feed`
(`items`, `status`, `health`, `digest`, `rate`). `classify review` records human facet
assignments and `classify metrics` shows telemetry. `fit-classifier` fits bundles
(`--model head` fits a linear head with a cross-validated threshold instead of centroids);
`taxonomy-audit` runs taxonomy maintenance. `titles-generate --config PATH`
pre-generates a bounded batch of display titles after ranking. Run it as a
separate job when pre-generation is useful. `reddit purge` is an explicit,
confirmed deletion operation.

`teacher-pass`, `gold-sample` and `fit-classifier` support preparing and
evaluating facet labels and models. The `export-evidence` CLI currently exits
with a scrubber-unavailable error when run directly.

`backlog mine` generates candidate drafts; `backlog list` and `backlog show` expose
the queue and evidence; `backlog review` records an attributed reviewer action.
Its explicit `--promote-as` options (`new`, `related`, `shared-epic`, `update`,
`status`) can write to Beads through `bd`. These are not implied by mining or
acceptance. Use `rumen backlog review --help` for the required actor, rationale,
task selection and operation-specific safeguards. The Python APIs also expose
candidate-family revision and undo/redo controls. `backlog release --dry-run`
previews release actions for approved drafts in one Beads store.

`run --digest` generates a digest after processing; `--digest-period-days` selects
the window. `digest --period-start` and `--period-end` accept explicit boundaries;
`--force` permits regeneration. The default digest is extractive. `--abstractive`
requires a configured LLM command; `--local-polish` uses a matching local model.
See [LLM configuration](docs/configuration.md) and the
[extension contracts](docs/extending.md).

When `backlog_mining_enabled` is true, `run` uses the combined refresh path:
curation, optional digest generation, then candidate mining. Scheduling and
operational notification delivery are integration choices; the job APIs expose
separate mining results and alert status.

## Project layout

| Path | Contents |
| --- | --- |
| [src/rumen/cli.py](src/rumen/cli.py) | CLI entry point |
| [src/rumen/config.py](src/rumen/config.py) | JSON loader and adapter builder |
| [src/rumen/adapters/base.py](src/rumen/adapters/base.py) | Normalized items and adapter protocols |
| [src/rumen/jobs.py](src/rumen/jobs.py) | Pipeline orchestration |
| [src/rumen/backlog_mining/](src/rumen/backlog_mining/__init__.py) | Candidate mining, evidence, review history, read-only task inventory, explicit promotion and session-plan projection |
| [src/rumen/models.py](src/rumen/models.py) | SQLAlchemy tables; see [data model](docs/data-model.md) |
| [src/rumen/db/migrate.py](src/rumen/db/migrate.py) | Alembic migration runner; revisions live alongside it. Set `RUMEN_MIGRATION_LOCATIONS` (os path separator list) to apply extra revision directories, for example a downstream distribution's own branch |
| [src/rumen/embeddings.py](src/rumen/embeddings.py) | Embedding provider seam |
| [src/rumen/llm.py](src/rumen/llm.py) | Subprocess LLM seam |
| [config.example.json](config.example.json) | Minimal configuration; adapter templates are listed above |
| [tests/feed/test_ingest.py](tests/feed/test_ingest.py) | Ingestion tests; other tests cover feed, taxonomy and backlog behavior |
| [pyproject.toml](pyproject.toml) | Dependencies, extras and tool settings |

## Tests

Install the development extras shown above, then run from the repository root:

```bash
pytest tests/feed/test_ingest.py tests/test_config_templates.py
ruff check src/ tests/ && ruff format --check src/ tests/ && pytest
```

The second line is the hard gate. Postgres tests skip without
`RUMEN_TEST_PG_DSN`. Real-model embedding tests are opt-in; heavier extras have
separate optional tests. See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution
expectations and [environment](docs/environment.md) for test controls.

## Limitations

- No source is enabled by default; you must configure and authorize each source.
- Optional adapters require their corresponding extras, such as `.[feeds]` for
  RSS/Atom and `.[reddit]` for Reddit.
- The default digest is extractive. Abstractive digest generation requires an
  explicitly configured LLM command.
- SQLite is suitable for local use; use Postgres for shared or production
  deployments.
- Backlog mining is opt-in and requires target/template configuration, usable
  evidence and task inventory, and a configured actionability backend. The built-in
  task-store integration requires `bd` and the intended repository context.
- There is no bundled autonomous coding, testing or merging loop. External
  development workflows execute approved tasks; session projection returns a plan,
  not a running agent or a completed change.

## Security

Please do not report vulnerabilities in public issues. Follow the private
reporting process in [SECURITY.md](SECURITY.md).

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md)
for setup, tests, pull-request expectations, and the public/private boundary.

## Provenance

The public repository history begins at a clean root commit. The release policy is
that private pre-launch history will not be published.

rumen is developed alongside a private codebase that runs ahead of it. Features
move here as they are made ready for public use. This README describes only what
this repository contains.

## License

rumen is licensed under the [MIT License](LICENSE).

# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases use
[semantic versioning](https://semver.org/spec/v2.0.0.html). While the major version is 0, a minor
release may add a subsystem and may change interfaces; a patch release only fixes defects and
documentation.

## [Unreleased]

### Added

- Web dashboard (`rumen web`) with HTMX browsing, views, digests, and backlog candidate review.
- Read-only Sources API (`rumen sources-api`) and OAuth-protected remote MCP search server (`rumen.remote_mcp`).
- Capture surfaces (`src/rumen/capture/`): API, CLI, MCP tool, and shared skill CLI library.
- Backlog auto-review (`rumen backlog auto-review`) with configurable `backlog_require_human_approval` (default `true`; set `false` for unattended auto-release).
- New adapters and templates: GitHub CLI auth (`github_auth`), `graze`, HTTP retry helper, X Likes (`likes`, `likes_cdp`), and Reddit upvoted template.
- Grouping release streams, classifier Tier-1 head (`tier1_head`), taxonomy gold sampling, evidence export (`rumen export-evidence`), health checks, digest delivery, citation metadata view, and X saved deduplication.
- Companion public packages: `packages/beads-curate` and `packages/graze`.

### Changed

- The installation docs, the contributor guide, the CI package smoke test and the error messages
  for missing optional extras use uv commands only (`uv sync`, `uv sync --extra`, `uv add`,
  `uvx`). uv is a stated prerequisite.
- Dependabot tracks the `uv` package ecosystem.
- Updated adapters, classifier cascade, grouping, ranking, taxonomy audit/materialization, and CLI/configuration docs.

## [0.1.0]

### Added

- First tagged release: a self-hosted engine that ingests, classifies, groups, ranks and
  digests the feeds you follow.

# graze

Modular, open-source, template-config-driven social and web explorer (Twitter/X first, plus Google News, Hacker News, Reddit, and RSS).

## Features

- **Programmatic-first crawl engine** with pluggable `Driver` (raw Chrome DevTools Protocol background-tab passive GraphQL capture + async HTTP) and `SourceAdapter` interfaces.
- **Anti-block pacing & fail-closed circuit breaker**: log-normal human-like delays, periodic reading pauses, rolling 24h read/write budgets, `x-rate-limit-remaining` soft throttle, and immediate hard stop on `/account/access`, CAPTCHA/Arkose/Cloudflare interstitials, or X error codes `326`/`226`/`401` (never fights CAPTCHAs).
- **Versioned UI-map & 3-tier self-healing**: deterministic cached selectors, pruned CDP Accessibility Tree healing, and structured screenshot + AXTree diagnostic triage artifacts.
- **Configurable exploration patterns & convergence**: breadth, depth (comments/replies + linked repos), profile mining, dynamic topic discovery, hard caps, and rolling novelty-rate stopping.
- **Opt-in account actions**: budget-gated idempotent follow/bookmark actions and safe Chrome bookmarks export (Netscape HTML + Manifest V3 Native Messaging host).
- **Sinks & digests**: self-contained SQLite store, Markdown/HTML email digest compiler, and Substack-ready draft compiler.
- **Single-source multi-surface plugin**: generates Claude Code, Codex, and Gemini CLI plugin/skill packages from `plugin/forge.toml`.

## Quick Start

```bash
cp config/graze.template.toml ~/.config/graze/config.local.toml
chmod 600 ~/.config/graze/config.local.toml
graze doctor --config ~/.config/graze/config.local.toml
graze run --config ~/.config/graze/config.local.toml --dry-run
```

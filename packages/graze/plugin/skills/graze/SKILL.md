---
name: graze
description: Prompt-driven social and web explorer. Expands a user prompt into keywords, domain terminology, and topics, then searches and explores Twitter/X, Reddit, Google News, Hacker News, RSS, and Bluesky via graze MCP/CLI with block-sensitive pacing and digest compilation.
---

# /graze

Use `graze` to explore social and web sources for a topic, research thread, or daily signal sweep.

## Workflow

1. **Derive search vocabulary from the user's prompt:**
   - Extract core concepts, synonyms, domain jargon, prominent repository/project names, and author handles relevant to the ask.
   - Build 3–6 crisp search queries tailored to each target site (short technical keywords for Twitter/X and HN; broader phrases + `when:7d` for Google News; topic/subreddit terms for Reddit).
2. **Run bounded exploration via `graze` MCP or CLI:**
   - Prefer `graze_search` / `graze_explore` MCP tools when the `graze` MCP server is connected, or run `graze explore --query "<q>" --sources twitter,google_news,hacker_news,bluesky --max-items 30`.
   - Respect anti-block pacing and circuit-breaker halts; never bypass a CAPTCHA or challenge page.
3. **Compile and summarize:**
   - Group high-signal discoveries by topic, highlighting linked repositories, articles, and key comment threads.
   - Use `graze_digest` (or `graze digest`) to emit Markdown/HTML email or Substack draft artifacts when requested.

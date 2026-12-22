"""Tests for graze email/Substack digest sinks and multi-surface plugin emission."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from graze.plugin_emit import SUPPORTED_SURFACES, build_plugins
from graze.sinks.email_digest import EmailDigestCompiler
from graze.sinks.substack_digest import SubstackDraftCompiler


def test_given_discovered_items_when_digests_compiled_then_email_and_substack_artifacts_written(
    tmp_path: Path,
) -> None:
    items = [
        {
            "source": "twitter",
            "title": "Hybrid BM25 and vector retrieval",
            "url": "https://example.org/hybrid-retrieval",
            "content": "Combining lexical BM25 with scalar quantization improves recall.",
            "topics": ["retrieval"],
            "links": ["https://github.com/example/hybrid"],
            "score": 0.92,
        },
        {
            "source": "hacker_news",
            "title": "Zero-copy IPC benchmarks",
            "url": "https://example.org/zero-copy",
            "content": "Shared-memory ring buffers cut tail latency.",
            "topics": ["systems"],
            "links": [],
            "score": 0.78,
        },
    ]

    email_compiler = EmailDigestCompiler(tmp_path / "email")
    email_out = email_compiler.write(items)
    assert email_out["item_count"] == 2
    assert Path(email_out["markdown_path"]).exists()
    assert Path(email_out["html_path"]).exists()
    assert "Hybrid BM25 and vector retrieval" in Path(email_out["markdown_path"]).read_text(
        encoding="utf-8"
    )

    substack_compiler = SubstackDraftCompiler(tmp_path / "substack")
    substack_out = substack_compiler.write(items)
    assert substack_out["published"] is False
    assert substack_out["item_count"] == 2
    assert Path(substack_out["html_path"]).exists()
    assert "https://github.com/example/hybrid" in Path(substack_out["html_path"]).read_text(
        encoding="utf-8"
    )

    fixed_now = datetime(2026, 12, 16, 8, 0, tzinfo=UTC)
    d1 = email_compiler.compile(items, generated_at=fixed_now)
    d2 = email_compiler.compile(items, generated_at=fixed_now)
    assert len({d1.idempotency_key, d2.idempotency_key}) == 1


def test_given_single_source_forge_toml_when_plugins_built_then_all_p0_surfaces_emit(
    tmp_path: Path,
) -> None:
    plugin_root = Path(__file__).resolve().parents[1] / "plugin"
    artifacts = build_plugins(plugin_root, tmp_path / "dist", surfaces=SUPPORTED_SURFACES)
    by_surface = {art.surface: art for art in artifacts}

    assert set(by_surface) == {"claude-code", "codex", "gemini"}

    cc_dir = by_surface["claude-code"].output_dir
    cc_meta = json.loads((cc_dir / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    cc_mcp = json.loads((cc_dir / ".mcp.json").read_text(encoding="utf-8"))
    assert cc_meta["name"] == "graze"
    assert cc_mcp["mcpServers"]["graze"]["command"] == "graze-mcp"
    assert (cc_dir / "skills" / "graze" / "SKILL.md").exists()

    codex_dir = by_surface["codex"].output_dir
    codex_meta = json.loads((codex_dir / "plugin.json").read_text(encoding="utf-8"))
    assert codex_meta["name"] == "graze"
    assert (codex_dir / ".agents" / "skills" / "graze" / "SKILL.md").exists()

    gemini_dir = by_surface["gemini"].output_dir
    gemini_meta = json.loads((gemini_dir / "plugin.json").read_text(encoding="utf-8"))
    assert gemini_meta["name"] == "graze"
    assert (gemini_dir / "skills" / "graze" / "SKILL.md").exists()

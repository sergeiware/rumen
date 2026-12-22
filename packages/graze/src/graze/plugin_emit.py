"""Single-source multi-surface plugin emitter for Claude Code, Codex, and Gemini CLI."""

from __future__ import annotations

import json
import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUPPORTED_SURFACES = ("claude-code", "codex", "gemini")


@dataclass(frozen=True)
class SurfaceArtifact:
    surface: str
    output_dir: Path
    files: tuple[Path, ...]


def load_forge_manifest(plugin_root: Path) -> dict[str, Any]:
    forge_path = plugin_root / "forge.toml"
    if not forge_path.exists():
        raise FileNotFoundError(f"missing forge.toml in {plugin_root}")
    data = tomllib.loads(forge_path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("unsupported forge.toml schema_version")
    return data


def _load_servers(plugin_root: Path, manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    servers: dict[str, dict[str, Any]] = {}
    for rel in manifest.get("components", {}).get("servers", []):
        raw = tomllib.loads((plugin_root / rel).read_text(encoding="utf-8"))
        server_id = raw["server"]["id"]
        local = raw["server"].get("local", {})
        servers[server_id] = {
            "command": local.get("command", "graze-mcp"),
            "args": list(local.get("args", [])),
        }
    return servers


def _copy_skills(plugin_root: Path, manifest: dict[str, Any], dest_skills_dir: Path) -> list[Path]:
    written: list[Path] = []
    for rel in manifest.get("components", {}).get("skills", []):
        src = plugin_root / rel
        skill_name = src.parent.name
        target = dest_skills_dir / skill_name / "SKILL.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
        written.append(target)
    return written


def emit_claude_code(plugin_root: Path, out_root: Path) -> SurfaceArtifact:
    manifest = load_forge_manifest(plugin_root)
    plugin_meta = manifest["plugin"]
    servers = _load_servers(plugin_root, manifest)
    dest = out_root / "claude-code"
    dest.mkdir(parents=True, exist_ok=True)

    plugin_json_path = dest / ".claude-plugin" / "plugin.json"
    plugin_json_path.parent.mkdir(parents=True, exist_ok=True)
    plugin_json_path.write_text(
        json.dumps(
            {
                "name": plugin_meta["name"],
                "version": plugin_meta["version"],
                "description": plugin_meta["description"],
                "license": plugin_meta.get("license", "MIT"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    mcp_json_path = dest / ".mcp.json"
    mcp_json_path.write_text(
        json.dumps({"mcpServers": servers}, indent=2) + "\n",
        encoding="utf-8",
    )

    skill_files = _copy_skills(plugin_root, manifest, dest / "skills")
    return SurfaceArtifact(
        surface="claude-code",
        output_dir=dest,
        files=(plugin_json_path, mcp_json_path, *skill_files),
    )


def emit_codex(plugin_root: Path, out_root: Path) -> SurfaceArtifact:
    manifest = load_forge_manifest(plugin_root)
    plugin_meta = manifest["plugin"]
    servers = _load_servers(plugin_root, manifest)
    dest = out_root / "codex"
    dest.mkdir(parents=True, exist_ok=True)

    plugin_json_path = dest / "plugin.json"
    plugin_json_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "name": plugin_meta["name"],
                "version": plugin_meta["version"],
                "description": plugin_meta["description"],
                "mcpServers": servers,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    skill_files = _copy_skills(plugin_root, manifest, dest / ".agents" / "skills")
    return SurfaceArtifact(
        surface="codex",
        output_dir=dest,
        files=(plugin_json_path, *skill_files),
    )


def emit_gemini(plugin_root: Path, out_root: Path) -> SurfaceArtifact:
    manifest = load_forge_manifest(plugin_root)
    plugin_meta = manifest["plugin"]
    servers = _load_servers(plugin_root, manifest)
    dest = out_root / "gemini"
    dest.mkdir(parents=True, exist_ok=True)

    plugin_json_path = dest / "plugin.json"
    plugin_json_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "name": plugin_meta["name"],
                "version": plugin_meta["version"],
                "description": plugin_meta["description"],
                "mcpServers": servers,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    skill_files = _copy_skills(plugin_root, manifest, dest / "skills")
    return SurfaceArtifact(
        surface="gemini",
        output_dir=dest,
        files=(plugin_json_path, *skill_files),
    )


def build_plugins(
    plugin_root: Path,
    out_root: Path,
    *,
    surfaces: tuple[str, ...] = SUPPORTED_SURFACES,
) -> list[SurfaceArtifact]:
    emitters = {
        "claude-code": emit_claude_code,
        "codex": emit_codex,
        "gemini": emit_gemini,
    }
    artifacts: list[SurfaceArtifact] = []
    for surface in surfaces:
        if surface not in emitters:
            raise ValueError(f"unsupported surface: {surface}")
        artifacts.append(emitters[surface](plugin_root, out_root))
    return artifacts

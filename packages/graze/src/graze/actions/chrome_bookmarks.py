"""Safe Netscape HTML Chrome bookmarks exporter and MV3 Native Messaging host."""

from __future__ import annotations

import hashlib
import html
import json
import os
import sqlite3
import struct
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO, Protocol

MAX_NATIVE_MESSAGE_BYTES = 1024 * 1024


@dataclass(frozen=True)
class BookmarkQueueItem:
    queue_id: str
    url: str
    title: str
    folder: str = "graze"
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    status: str = "pending"

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "id": self.queue_id,
            "url": self.url,
            "title": self.title,
            "folder": self.folder,
            "created_at": self.created_at.isoformat(),
        }


class BookmarkQueueStore(Protocol):
    def enqueue(self, url: str, title: str, *, folder: str = "graze") -> BookmarkQueueItem: ...

    def pull_pending(self, *, limit: int = 50) -> list[BookmarkQueueItem]: ...

    def ack(self, queue_ids: Sequence[str]) -> list[str]: ...

    def list_all(self) -> list[BookmarkQueueItem]: ...


class SqliteBookmarkQueue:
    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path).expanduser()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chrome_bookmark_queue (
                    queue_id TEXT PRIMARY KEY,
                    url TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    folder TEXT NOT NULL DEFAULT 'graze',
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL,
                    acked_at TEXT
                )
                """
            )

    def enqueue(self, url: str, title: str, *, folder: str = "graze") -> BookmarkQueueItem:
        clean_url = url.strip()
        clean_title = (title or clean_url).strip()
        queue_id = hashlib.sha256(clean_url.encode("utf-8")).hexdigest()[:16]
        now = datetime.now(UTC)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO chrome_bookmark_queue
                    (queue_id, url, title, folder, status, created_at)
                VALUES (?, ?, ?, ?, 'pending', ?)
                """,
                (queue_id, clean_url, clean_title, folder, now.isoformat()),
            )
            row = conn.execute(
                """
                SELECT queue_id, url, title, folder, status, created_at
                FROM chrome_bookmark_queue
                WHERE url = ?
                """,
                (clean_url,),
            ).fetchone()
        return self._row_to_item(row)

    def pull_pending(self, *, limit: int = 50) -> list[BookmarkQueueItem]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT queue_id, url, title, folder, status, created_at
                FROM chrome_bookmark_queue
                WHERE status = 'pending'
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def ack(self, queue_ids: Sequence[str]) -> list[str]:
        acked: list[str] = []
        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            for qid in queue_ids:
                cursor = conn.execute(
                    """
                    UPDATE chrome_bookmark_queue
                    SET status = 'acked', acked_at = ?
                    WHERE queue_id = ? AND status != 'acked'
                    """,
                    (now_iso, qid),
                )
                if cursor.rowcount > 0:
                    acked.append(qid)
        return acked

    def list_all(self) -> list[BookmarkQueueItem]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT queue_id, url, title, folder, status, created_at
                FROM chrome_bookmark_queue
                ORDER BY created_at ASC
                """
            ).fetchall()
        return [self._row_to_item(row) for row in rows]

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> BookmarkQueueItem:
        return BookmarkQueueItem(
            queue_id=str(row["queue_id"]),
            url=str(row["url"]),
            title=str(row["title"]),
            folder=str(row["folder"]),
            created_at=datetime.fromisoformat(str(row["created_at"])),
            status=str(row["status"]),
        )


def _attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class ChromeBookmarksSink:
    name = "chrome_bookmarks"

    def __init__(
        self,
        export_path: str | Path,
        *,
        queue_store: BookmarkQueueStore | None = None,
        folder_name: str = "graze",
        allow_chrome_bookmark: bool = True,
        dry_run: bool = False,
    ) -> None:
        self._export_path = Path(export_path).expanduser()
        self._queue_store = queue_store
        self._folder_name = folder_name
        self._allow_chrome_bookmark = allow_chrome_bookmark
        self._dry_run = dry_run

    def render_netscape_html(self, items: Sequence[BookmarkQueueItem]) -> str:
        by_folder: dict[str, list[BookmarkQueueItem]] = {}
        for item in items:
            by_folder.setdefault(item.folder or self._folder_name, []).append(item)

        lines = [
            "<!DOCTYPE NETSCAPE-Bookmark-file-1>",
            '<META HTTP-EQUIV="Content-Type" CONTENT="text/html; charset=UTF-8">',
            "<TITLE>Bookmarks</TITLE>",
            "<H1>Bookmarks</H1>",
            "<DL><p>",
        ]
        for folder, folder_items in by_folder.items():
            escaped_folder = html.escape(folder, quote=True)
            lines.append(f"    <DT><H3>{escaped_folder}</H3>")
            lines.append("    <DL><p>")
            for item in folder_items:
                ts = int(item.created_at.timestamp())
                escaped_url = html.escape(item.url, quote=True)
                escaped_title = html.escape(item.title or item.url, quote=False)
                lines.append(
                    f'        <DT><A HREF="{escaped_url}" ADD_DATE="{ts}">{escaped_title}</A>'
                )
            lines.append("    </DL><p>")
        lines.append("</DL><p>")
        return "\n".join(lines) + "\n"

    def export_items(self, items: Sequence[Any]) -> dict[str, Any]:
        if not self._allow_chrome_bookmark:
            return {"status": "skipped_disabled", "exported": 0, "enqueued": 0}

        seen_urls: set[str] = set()
        normalized: list[BookmarkQueueItem] = []
        for raw in items:
            url = str(_attr(raw, "url", "") or "").strip()
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            title = str(_attr(raw, "title", "") or url).strip()
            folder = str(_attr(raw, "folder", "") or self._folder_name).strip()
            if self._queue_store is not None and not self._dry_run:
                queued = self._queue_store.enqueue(url, title, folder=folder)
                normalized.append(queued)
            else:
                qid = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
                normalized.append(
                    BookmarkQueueItem(queue_id=qid, url=url, title=title, folder=folder)
                )

        if self._dry_run:
            return {
                "status": "dry_run",
                "exported": len(normalized),
                "enqueued": 0,
                "export_path": str(self._export_path),
            }

        all_for_html = self._queue_store.list_all() if self._queue_store is not None else normalized
        html_doc = self.render_netscape_html(all_for_html)
        self._export_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self._export_path.parent), prefix=".graze-bookmarks-", suffix=".html"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(html_doc)
            os.replace(tmp_name, self._export_path)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)

        return {
            "status": "exported",
            "exported": len(all_for_html),
            "enqueued": len(normalized) if self._queue_store is not None else 0,
            "export_path": str(self._export_path),
        }

    def write(self, items: Sequence[Any]) -> dict[str, Any]:
        return self.export_items(items)


def read_native_message(stream: BinaryIO) -> dict[str, Any] | None:
    header = stream.read(4)
    if not header:
        return None
    if len(header) < 4:
        raise ValueError("truncated native messaging length prefix")
    (length,) = struct.unpack("<I", header)
    if length == 0 or length > MAX_NATIVE_MESSAGE_BYTES:
        raise ValueError(f"invalid native messaging payload length: {length}")
    payload = stream.read(length)
    if len(payload) < length:
        raise ValueError("truncated native messaging payload")
    decoded = json.loads(payload.decode("utf-8"))
    if not isinstance(decoded, dict):
        raise ValueError("native messaging payload must be a JSON object")
    return decoded


def write_native_message(stream: BinaryIO, message: dict[str, Any]) -> None:
    encoded = json.dumps(message, separators=(",", ":")).encode("utf-8")
    if len(encoded) > MAX_NATIVE_MESSAGE_BYTES:
        raise ValueError("outgoing native message exceeds 1 MiB limit")
    stream.write(struct.pack("<I", len(encoded)))
    stream.write(encoded)
    stream.flush()


class NativeMessagingHost:
    def __init__(self, queue_store: BookmarkQueueStore) -> None:
        self._queue_store = queue_store

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any]:
        msg_type = str(message.get("type") or "").strip().lower()
        if msg_type == "ping":
            return {"type": "pong"}
        if msg_type == "pull":
            raw_limit = message.get("limit", 50)
            limit = int(raw_limit) if isinstance(raw_limit, int) and raw_limit > 0 else 50
            pending = self._queue_store.pull_pending(limit=limit)
            return {
                "type": "items",
                "items": [item.to_wire_dict() for item in pending],
            }
        if msg_type == "ack":
            ids = [str(qid) for qid in (message.get("ids") or []) if str(qid).strip()]
            acked = self._queue_store.ack(ids)
            return {"type": "ack_ok", "acked": acked}
        return {"type": "error", "error": f"unknown message type: {msg_type}"}

    def serve_once(
        self,
        stdin: BinaryIO | None = None,
        stdout: BinaryIO | None = None,
    ) -> bool:
        in_stream = stdin if stdin is not None else sys.stdin.buffer
        out_stream = stdout if stdout is not None else sys.stdout.buffer
        message = read_native_message(in_stream)
        if message is None:
            return False
        response = self.handle_message(message)
        write_native_message(out_stream, response)
        return True

    def serve_forever(
        self,
        stdin: BinaryIO | None = None,
        stdout: BinaryIO | None = None,
    ) -> int:
        handled = 0
        while self.serve_once(stdin=stdin, stdout=stdout):
            handled += 1
        return handled

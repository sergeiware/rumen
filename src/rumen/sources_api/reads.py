from __future__ import annotations

import base64
import binascii
import html
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import and_, func, not_, or_, select, tuple_
from sqlalchemy.engine import Engine

from rumen.adapters import is_x_derived
from rumen.citation_meta import citation_meta
from rumen.models import Digest, FeedItem, FeedRun, GraphObservation, TopicEntity
from rumen.sources_api.citation import build_citation
from rumen.sources_api.contract import (
    ApiError,
    EntityOut,
    ItemOut,
    NeighbourOut,
    NeighboursPage,
    ObservationOut,
    SourceOut,
    _Strict,
)
from rumen.sources_api.matcher import Matcher, cut_short_links, has_short_link, is_short_link
from rumen.sources_api.settings import Settings
from rumen.x_dedup import x_derived_source_clause

_MAX_TEXT_PARAM = 200
_X_TITLE_MAX_CHARS = 110
_RELEVANCE_CANDIDATE_CAP = 500
_ENTITY_ITEMS_MAX = 20
_ENTITY_OBSERVATIONS_MAX = 50
_NEIGHBOURS_DEFAULT = 10
_NEIGHBOURS_MAX = 25
_VALID_SORTS = frozenset({"newest", "relevance"})
_X_SOURCE_ALIASES = frozenset({"twitter", "x"})
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STRIP_BLOCK_ELEMENTS = re.compile(
    r"<(script|style|svg)\b[^>]*>.*?</\1\s*>", re.IGNORECASE | re.DOTALL
)
_BLOCK_HTML_TAG = re.compile(
    r"</?(?:br|p|li|ul|ol|div|pre|details|summary|h[1-6]|tr|td|th|blockquote|hr)\b[^>]*>",
    re.IGNORECASE,
)
_ANY_HTML_TAG = re.compile(r"</?[A-Za-z!][^>]*>")
_UNCLOSED_HTML_TAG = re.compile(r"</?[A-Za-z!][^>]*$")
_ACTIVE = and_(FeedItem.status == "active", FeedItem.source_deleted_at.is_(None))
_ITEM_COLUMNS = (
    FeedItem.id,
    FeedItem.source,
    FeedItem.source_id,
    FeedItem.url,
    FeedItem.title,
    FeedItem.content,
    FeedItem.author,
    FeedItem.published_at,
    FeedItem.category,
    FeedItem.tags,
    FeedItem.matched_keywords,
    FeedItem.topic_entity_id,
)


class DigestEntryOut(_Strict):
    title: str
    source: str
    summary: str
    action: str
    sources: list[str]


class DigestOut(_Strict):
    id: int
    period_start: str
    period_end: str
    generated_at: str
    entries: list[DigestEntryOut]


@dataclass
class ScanStats:
    scanned: int = 0
    served: int = 0
    withheld: int = 0

    def record(self, served: bool) -> None:
        self.scanned += 1
        if served:
            self.served += 1
        else:
            self.withheld += 1


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat()


def _strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _text_param(value: str | None) -> str | None:
    if value is None or value == "":
        return None
    if len(value) > _MAX_TEXT_PARAM:
        raise ApiError("bad_request")
    return value


def _datetime_param(value: str | None) -> datetime | None:
    value = _text_param(value)
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise ApiError("bad_request") from None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _limit_param(value: int | str | None, maximum: int) -> int:
    if value is None or value == "":
        return min(20, maximum)
    if isinstance(value, bool):
        raise ApiError("bad_request")
    if isinstance(value, str):
        if not value.isascii() or not value.isdigit():
            raise ApiError("bad_request")
        value = value.lstrip("0")
        if not value:
            raise ApiError("bad_request")
        if len(value) > len(str(maximum)):
            return maximum
        value = int(value)
    if not isinstance(value, int) or value < 1:
        raise ApiError("bad_request")
    return min(value, maximum)


def id_param(value: int | str) -> int:
    if isinstance(value, bool):
        raise ApiError("bad_request")
    if isinstance(value, str):
        if not value.isascii() or not value.isdigit() or len(value) > 18:
            raise ApiError("bad_request")
        value = int(value)
    if not isinstance(value, int) or value < 1:
        raise ApiError("bad_request")
    return value


def _encode_cursor(published_at: datetime, item_id: int) -> str:
    raw = f"{_iso(published_at)}|{item_id}".encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode_cursor(cursor: str | None) -> tuple[datetime, int] | None:
    cursor = _text_param(cursor)
    if cursor is None:
        return None
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)).decode()
        stamp, _, item_id = raw.partition("|")
        return datetime.fromisoformat(stamp), id_param(item_id)
    except (binascii.Error, UnicodeDecodeError, ValueError, ApiError):
        raise ApiError("bad_request") from None


def _encode_relevance_cursor(offset: int) -> str:
    raw = f"r|{offset}".encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode_relevance_cursor(cursor: str | None) -> int:
    cursor = _text_param(cursor)
    if cursor is None:
        return 0
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)).decode()
        prefix, sep, offset_str = raw.partition("|")
        if prefix != "r" or not sep or not offset_str.isdigit():
            raise ValueError
        offset = int(offset_str)
        if offset < 0:
            raise ValueError
        return offset
    except (binascii.Error, UnicodeDecodeError, ValueError):
        raise ApiError("bad_request") from None


def _sort_param(value: str | None) -> str:
    value = _text_param(value)
    if value is None:
        return "newest"
    if value not in _VALID_SORTS:
        raise ApiError("bad_request")
    return value


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _bm25_scores(
    query_terms: list[str],
    docs: list[list[str]],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    if not docs or not query_terms:
        return [0.0] * len(docs)
    n_docs = len(docs)
    avgdl = sum(len(doc) for doc in docs) / n_docs or 1.0
    unique_terms = list(dict.fromkeys(query_terms))
    df: Counter[str] = Counter()
    doc_freqs: list[Counter[str]] = []
    for doc in docs:
        counts = Counter(doc)
        doc_freqs.append(counts)
        for term in unique_terms:
            if counts[term] > 0:
                df[term] += 1
    scores: list[float] = []
    for doc, counts in zip(docs, doc_freqs, strict=True):
        dl = len(doc)
        total = 0.0
        for term in unique_terms:
            tf = counts[term]
            if tf == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            total += idf * (tf * (k1 + 1.0) / denom)
        scores.append(total)
    return scores


def _naive_utc(value: datetime) -> datetime:
    return value.astimezone(UTC).replace(tzinfo=None) if value.tzinfo else value


def _strip_html(text: str) -> str:
    cleaned = _STRIP_BLOCK_ELEMENTS.sub(" ", text)
    cleaned = _BLOCK_HTML_TAG.sub("\n", cleaned)
    cleaned = _ANY_HTML_TAG.sub("", cleaned)
    cleaned = _UNCLOSED_HTML_TAG.sub("", cleaned)
    return html.unescape(cleaned)


def _collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def _truncate_words(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if text[limit].isspace():
        return text[:limit].rstrip()
    cut = text.rfind(" ", 0, limit)
    if cut > 0:
        return text[:cut].rstrip()
    return text[:limit]


def _x_saved_title(text: str, limit: int = _X_TITLE_MAX_CHARS) -> str:
    cleaned = _strip_html(text)
    first_line = ""
    for line in cleaned.splitlines():
        candidate = _collapse_whitespace(line)
        if candidate:
            first_line = candidate
            break
    return _truncate_words(first_line, limit)


class SourcesReader:
    def __init__(self, engine: Engine, settings: Settings, stats: ScanStats | None = None):
        self._engine = engine
        self._settings = settings
        self.stats = stats

    def _label(self, source: str) -> str:
        return self._settings.neutral_x_label if is_x_derived(source) else source

    def _record(self, served: bool) -> None:
        if self.stats is not None:
            self.stats.record(served)

    def _cut(self, text: str | None) -> str | None:
        if text is None:
            return None
        return cut_short_links(text, self._settings.short_link_hosts)

    def _served(
        self, matcher: Matcher, record: dict, texts: list[str | None], tally: bool = True
    ) -> bool:
        hosts = self._settings.short_link_hosts
        served = not matcher.hit_value(record) and not any(
            text and has_short_link(text, hosts) for text in texts
        )
        if tally:
            self._record(served)
        return served

    def _item(self, row, matcher: Matcher, tally: bool = True) -> dict | None:
        if is_short_link(row.url, self._settings.short_link_hosts):
            if tally:
                self._record(False)
            return None
        content = self._cut(row.content)
        clean_content = _collapse_whitespace(_strip_html(content)) if content is not None else None
        excerpt = (
            _truncate_words(clean_content, self._settings.excerpt_chars) if clean_content else None
        )
        raw_title = self._cut(row.title) or ""
        if is_x_derived(row.source):
            title = _x_saved_title(raw_title, _X_TITLE_MAX_CHARS)
            if excerpt == title:
                excerpt = None
        else:
            title = _collapse_whitespace(_strip_html(raw_title))
        record = ItemOut(
            id=row.id,
            source=self._label(row.source),
            title=title,
            url=row.url,
            author=self._cut(row.author),
            published_at=_iso(row.published_at) or "",
            category=row.category,
            tags=_strings(row.tags),
            matched_keywords=_strings(row.matched_keywords),
            excerpt=excerpt,
            topic_entity_id=row.topic_entity_id,
        ).to_payload()
        texts = [record["title"], record["author"], record["excerpt"]]
        return record if self._served(matcher, record, texts, tally) else None

    def _source_filter(self, source: str | None):
        if source is None:
            return None
        lowered = source.casefold()
        if lowered in _X_SOURCE_ALIASES or source == self._settings.neutral_x_label:
            return x_derived_source_clause()
        if source.endswith("*"):
            prefix = source[:-1]
            if not prefix or "*" in prefix:
                raise ApiError("bad_request")
            prefix_lower = prefix.casefold()
            if (
                prefix_lower.startswith("bookmarks")
                or prefix_lower.startswith("likes")
                or is_x_derived(prefix.rstrip(":"))
            ):
                return False
            escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            like_clause = FeedItem.source.like(f"{escaped}%", escape="\\")
            if self._settings.neutral_x_label.startswith(prefix):
                return or_(x_derived_source_clause(), like_clause)
            return and_(not_(x_derived_source_clause()), like_clause)
        if is_x_derived(source):
            return False
        return FeedItem.source == source

    def _unknown_source_hint(self, source: str, matcher: Matcher) -> str | None:
        with self._engine.connect() as connection:
            raw_sources = connection.scalars(
                select(FeedItem.source).where(_ACTIVE).distinct()
            ).all()
        labels = sorted(
            {
                label
                for raw in raw_sources
                for label in (self._label(raw),)
                if not matcher.hit(label)
            }
        )
        if not labels:
            return f"No active source matches '{source}'. Call list_sources to inspect available labels."
        lowered = source.casefold()
        if lowered in _X_SOURCE_ALIASES or source == self._settings.neutral_x_label:
            if self._settings.neutral_x_label in labels:
                return None
        elif source.endswith("*"):
            prefix = source[:-1]
            if any(label.startswith(prefix) for label in labels):
                return None
        elif source in labels:
            return None
        prefixes = sorted({f"{label.partition(':')[0]}:*" for label in labels if ":" in label})
        sample = (labels[:5] + [p for p in prefixes if p not in labels][:3])[:6]
        return (
            f"No active source matches '{source}'. Call list_sources to inspect available labels "
            f"(examples: {', '.join(sample)})."
        )

    def _search_relevance(
        self,
        matcher: Matcher,
        base_query,
        *,
        q: str,
        page: int,
        cursor: str | None,
        source: str | None,
    ) -> dict:
        offset = _decode_relevance_cursor(cursor)
        terms = _tokenize(q)
        if terms:
            term_clauses = []
            for term in dict.fromkeys(terms):
                escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                pattern = f"%{escaped}%"
                term_clauses.append(
                    or_(
                        FeedItem.title.ilike(pattern, escape="\\"),
                        FeedItem.content.ilike(pattern, escape="\\"),
                    )
                )
            base_query = base_query.where(or_(*term_clauses))
        else:
            escaped = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            pattern = f"%{escaped}%"
            base_query = base_query.where(
                or_(
                    FeedItem.title.ilike(pattern, escape="\\"),
                    FeedItem.content.ilike(pattern, escape="\\"),
                )
            )

        with self._engine.connect() as connection:
            rows = connection.execute(
                base_query.order_by(FeedItem.published_at.desc(), FeedItem.id.desc()).limit(
                    _RELEVANCE_CANDIDATE_CAP
                )
            ).all()

        candidates: list[tuple[Any, dict, list[str]]] = []
        seen_x_keys: set[str] = set()
        for row in rows:
            if is_x_derived(row.source):
                x_key = (row.source_id or "").strip() or row.url
                if x_key in seen_x_keys:
                    continue
            else:
                x_key = None
            item = self._item(row, matcher)
            if item is None:
                continue
            if x_key is not None:
                seen_x_keys.add(x_key)
            title_tokens = _tokenize(item["title"])
            body_text = _collapse_whitespace(_strip_html(row.content or ""))
            body_tokens = _tokenize(body_text)
            candidates.append((row, item, title_tokens * 2 + body_tokens))

        scores = _bm25_scores(terms, [doc for _, _, doc in candidates])
        ranked = sorted(
            zip(scores, candidates, strict=True),
            key=lambda pair: (
                pair[0],
                _naive_utc(pair[1][0].published_at),
                pair[1][0].id,
            ),
            reverse=True,
        )
        sliced = ranked[offset : offset + page]
        items = [entry[1][1] for entry in sliced]
        next_cursor = (
            _encode_relevance_cursor(offset + page) if offset + page < len(ranked) else None
        )
        result: dict[str, Any] = {"items": items, "next_cursor": next_cursor}
        if not items and source is not None and offset == 0:
            hint = self._unknown_source_hint(source, matcher)
            if hint is not None:
                result["hint"] = hint
        return result

    def search_items(
        self,
        matcher: Matcher,
        *,
        q: str | None = None,
        source: str | None = None,
        since: str | None = None,
        until: str | None = None,
        limit: int | str | None = None,
        cursor: str | None = None,
        sort: str | None = None,
    ) -> dict:
        q = _text_param(q)
        source = _text_param(source)
        since_at = _datetime_param(since)
        until_at = _datetime_param(until)
        page = _limit_param(limit, self._settings.page_limit_max)
        sort_mode = _sort_param(sort)
        query = select(*_ITEM_COLUMNS).where(_ACTIVE)
        source_clause = self._source_filter(source)
        if source_clause is False:
            result: dict[str, Any] = {"items": [], "next_cursor": None}
            if source is not None:
                hint = self._unknown_source_hint(source, matcher)
                if hint is not None:
                    result["hint"] = hint
            return result
        if source_clause is not None:
            query = query.where(source_clause)
        if since_at is not None:
            query = query.where(FeedItem.published_at >= _naive_utc(since_at))
        if until_at is not None:
            query = query.where(FeedItem.published_at <= _naive_utc(until_at))
        if sort_mode == "relevance" and q is not None:
            return self._search_relevance(
                matcher, query, q=q, page=page, cursor=cursor, source=source
            )
        after = _decode_cursor(cursor)
        if q is not None:
            escaped = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            pattern = f"%{escaped}%"
            query = query.where(
                or_(
                    FeedItem.title.ilike(pattern, escape="\\"),
                    FeedItem.content.ilike(pattern, escape="\\"),
                )
            )
        base_query = query
        items: list[dict] = []
        seen_x_keys: set[str] = set()
        last_consumed = None
        has_more = False
        with self._engine.connect() as connection:
            cursor_after = after
            for _ in range(10):
                batch_query = base_query
                if cursor_after is not None:
                    stamp, item_id = cursor_after
                    stamp = _naive_utc(stamp)
                    batch_query = batch_query.where(
                        or_(
                            FeedItem.published_at < stamp,
                            and_(FeedItem.published_at == stamp, FeedItem.id < item_id),
                        )
                    )
                batch_query = batch_query.order_by(
                    FeedItem.published_at.desc(), FeedItem.id.desc()
                ).limit(page)
                rows = connection.execute(batch_query).all()
                if not rows:
                    has_more = False
                    break
                skipped_dups = 0
                for idx, row in enumerate(rows):
                    if is_x_derived(row.source):
                        x_key = (row.source_id or "").strip() or row.url
                        if x_key in seen_x_keys:
                            skipped_dups += 1
                            last_consumed = row
                            continue
                    else:
                        x_key = None
                    item = self._item(row, matcher)
                    last_consumed = row
                    if item is not None:
                        if x_key is not None:
                            seen_x_keys.add(x_key)
                        items.append(item)
                        if len(items) == page:
                            has_more = (idx + 1 < len(rows)) or (len(rows) == page)
                            break
                if len(items) == page:
                    break
                if skipped_dups == 0 or len(rows) < page:
                    has_more = len(rows) == page
                    break
                cursor_after = (rows[-1].published_at, rows[-1].id)
        next_cursor = (
            _encode_cursor(last_consumed.published_at, last_consumed.id)
            if has_more and last_consumed is not None
            else None
        )
        result = {"items": items, "next_cursor": next_cursor}
        if not items and source is not None and after is None:
            hint = self._unknown_source_hint(source, matcher)
            if hint is not None:
                result["hint"] = hint
        return result

    def get_item(self, matcher: Matcher, item_id: int | str) -> dict:
        wanted = id_param(item_id)
        query = select(*_ITEM_COLUMNS).where(_ACTIVE, FeedItem.id == wanted)
        with self._engine.connect() as connection:
            row = connection.execute(query).first()
        item = self._item(row, matcher) if row is not None else None
        if item is None:
            raise ApiError("not_found")
        return item

    def cite_item(self, matcher: Matcher, item_id: int | str, fmt: str) -> dict:
        wanted = id_param(item_id)
        query = (
            select(*_ITEM_COLUMNS, citation_meta.c.doi, citation_meta.c.venue)
            .join(citation_meta, citation_meta.c.id == FeedItem.id)
            .where(_ACTIVE, FeedItem.id == wanted)
        )
        with self._engine.connect() as connection:
            row = connection.execute(query).first()
        item = self._item(row, matcher) if row is not None else None
        if item is None:
            raise ApiError("not_found")
        return build_citation(wanted, item, row.doi, row.venue, fmt)

    def _clean_observations(
        self, raw_obs: list[tuple[str, str]], matcher: Matcher
    ) -> list[tuple[str, str]]:
        hosts = self._settings.short_link_hosts
        cleaned: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for kind, value in sorted(raw_obs):
            pair = (kind, value)
            if pair in seen:
                continue
            if (
                matcher.hit(kind)
                or matcher.hit(value)
                or is_short_link(value, hosts)
                or has_short_link(value, hosts)
            ):
                continue
            seen.add(pair)
            cleaned.append(pair)
            if len(cleaned) >= _ENTITY_OBSERVATIONS_MAX:
                break
        return cleaned

    def get_entity(self, matcher: Matcher, entity_id: int | str) -> dict:
        wanted = id_param(entity_id)
        hosts = self._settings.short_link_hosts
        entity_query = select(
            TopicEntity.id,
            TopicEntity.canonical_title,
            TopicEntity.display_title,
            TopicEntity.canonical_url,
            TopicEntity.category,
            TopicEntity.earliest_seen,
            TopicEntity.source_count,
            TopicEntity.relevance_score,
        ).where(TopicEntity.id == wanted)
        items_query = (
            select(*_ITEM_COLUMNS)
            .where(_ACTIVE, FeedItem.topic_entity_id == wanted)
            .order_by(FeedItem.published_at.desc(), FeedItem.id.desc())
        )
        with self._engine.connect() as connection:
            entity = connection.execute(entity_query).first()
            if entity is None or is_short_link(entity.canonical_url, hosts):
                raise ApiError("not_found")
            item_rows = connection.execute(items_query).all()
            items: list[dict] = []
            served_ids: list[int] = []
            seen_x_keys: set[str] = set()
            for row in item_rows:
                if is_x_derived(row.source):
                    x_key = (row.source_id or "").strip() or row.url
                    if x_key in seen_x_keys:
                        continue
                else:
                    x_key = None
                item = self._item(row, matcher)
                if item is None:
                    continue
                if x_key is not None:
                    seen_x_keys.add(x_key)
                served_ids.append(row.id)
                if len(items) < _ENTITY_ITEMS_MAX:
                    items.append(item)
            if not items:
                raise ApiError("not_found")
            obs_rows = connection.execute(
                select(GraphObservation.kind, GraphObservation.value)
                .where(
                    GraphObservation.pointer_id.in_(served_ids),
                    GraphObservation.retracted_at.is_(None),
                )
                .distinct()
            ).all()

        clean_obs = self._clean_observations([(r.kind, r.value) for r in obs_rows], matcher)
        canonical_title = _collapse_whitespace(_strip_html(self._cut(entity.canonical_title) or ""))
        display_title = (
            _collapse_whitespace(_strip_html(self._cut(entity.display_title) or ""))
            if entity.display_title
            else None
        )
        record = EntityOut(
            id=entity.id,
            canonical_title=canonical_title,
            display_title=display_title,
            canonical_url=entity.canonical_url,
            category=entity.category,
            earliest_seen=_iso(entity.earliest_seen) or "",
            source_count=len(served_ids),
            relevance_score=entity.relevance_score,
            items=[ItemOut.model_validate(item) for item in items],
            observations=[ObservationOut(kind=k, value=v) for k, v in clean_obs],
        ).to_payload()
        texts = [record["canonical_title"], record["display_title"], record["canonical_url"]]
        if not self._served(matcher, record, texts):
            raise ApiError("not_found")
        return record

    def get_entity_neighbours(
        self,
        matcher: Matcher,
        entity_id: int | str,
        *,
        limit: int | str | None = None,
    ) -> dict:
        wanted = id_param(entity_id)
        cap = (
            _NEIGHBOURS_DEFAULT
            if limit is None or limit == ""
            else _limit_param(limit, _NEIGHBOURS_MAX)
        )
        seed = self.get_entity(matcher, wanted)
        seed_obs = [(obs["kind"], obs["value"]) for obs in seed["observations"]]
        if not seed_obs:
            return NeighboursPage(entity_id=wanted, neighbours=[]).model_dump()

        hosts = self._settings.short_link_hosts
        with self._engine.connect() as connection:
            shared_rows = connection.execute(
                select(
                    FeedItem.topic_entity_id,
                    GraphObservation.kind,
                    GraphObservation.value,
                )
                .join(FeedItem, GraphObservation.pointer_id == FeedItem.id)
                .where(
                    _ACTIVE,
                    FeedItem.topic_entity_id.is_not(None),
                    FeedItem.topic_entity_id != wanted,
                    GraphObservation.retracted_at.is_(None),
                    tuple_(GraphObservation.kind, GraphObservation.value).in_(seed_obs),
                )
                .distinct()
            ).all()

            by_entity: dict[int, set[tuple[str, str]]] = defaultdict(set)
            for row in shared_rows:
                by_entity[row.topic_entity_id].add((row.kind, row.value))

            if not by_entity:
                return NeighboursPage(entity_id=wanted, neighbours=[]).model_dump()

            ordered_ids = [
                eid
                for eid, _ in sorted(by_entity.items(), key=lambda pair: (-len(pair[1]), pair[0]))[
                    : cap * 3
                ]
            ]
            entity_rows = {
                row.id: row
                for row in connection.execute(
                    select(
                        TopicEntity.id,
                        TopicEntity.canonical_title,
                        TopicEntity.display_title,
                        TopicEntity.canonical_url,
                    ).where(TopicEntity.id.in_(ordered_ids))
                ).all()
            }
            item_rows = connection.execute(
                select(*_ITEM_COLUMNS).where(_ACTIVE, FeedItem.topic_entity_id.in_(ordered_ids))
            ).all()

        items_by_entity: dict[int, list] = defaultdict(list)
        for row in item_rows:
            items_by_entity[row.topic_entity_id].append(row)

        neighbours: list[NeighbourOut] = []
        for eid in ordered_ids:
            if len(neighbours) >= cap:
                break
            entity = entity_rows.get(eid)
            if entity is None or is_short_link(entity.canonical_url, hosts):
                continue
            if not any(
                self._item(row, matcher, tally=False) is not None
                for row in items_by_entity.get(eid, ())
            ):
                continue
            raw_title = entity.display_title or entity.canonical_title
            title = _collapse_whitespace(_strip_html(self._cut(raw_title) or ""))
            shared = sorted(by_entity[eid])
            candidate = NeighbourOut(
                entity_id=entity.id,
                title=title,
                canonical_url=entity.canonical_url,
                shared_observations=[ObservationOut(kind=k, value=v) for k, v in shared],
                shared_count=len(shared),
            )
            dumped = candidate.model_dump()
            if self._served(matcher, dumped, [dumped["title"], dumped["canonical_url"]]):
                neighbours.append(candidate)

        return NeighboursPage(entity_id=wanted, neighbours=neighbours).model_dump()

    def list_sources(self, matcher: Matcher) -> dict:
        items = select(*_ITEM_COLUMNS).where(_ACTIVE)
        latest = (
            select(FeedRun.source, func.max(FeedRun.completed_at).label("completed_at"))
            .where(FeedRun.completed_at.is_not(None))
            .group_by(FeedRun.source)
            .subquery()
        )
        runs = select(FeedRun.source, FeedRun.status, FeedRun.completed_at).join(
            latest,
            and_(FeedRun.source == latest.c.source, FeedRun.completed_at == latest.c.completed_at),
        )
        with self._engine.connect() as connection:
            item_rows = connection.execute(items).all()
            run_rows = connection.execute(runs).all()
        merged: dict[str, dict] = {}
        seen_x_keys: set[str] = set()
        for item_row in item_rows:
            if is_x_derived(item_row.source):
                x_key = (item_row.source_id or "").strip() or item_row.url
                if x_key in seen_x_keys:
                    continue
            else:
                x_key = None
            if self._item(item_row, matcher, tally=False) is None:
                continue
            if x_key is not None:
                seen_x_keys.add(x_key)
            row = merged.setdefault(
                self._label(item_row.source), {"count": 0, "newest": None, "run": None}
            )
            row["count"] += 1
            newest = item_row.published_at
            if newest is not None and (row["newest"] is None or newest > row["newest"]):
                row["newest"] = newest
        for source, status, completed_at in run_rows:
            row = merged.setdefault(self._label(source), {"count": 0, "newest": None, "run": None})
            if row["run"] is None or completed_at > row["run"][1]:
                row["run"] = (status, completed_at)
        sources = []
        for label in sorted(merged):
            row = merged[label]
            record = SourceOut(
                source=label,
                kind=label.partition(":")[0],
                item_count=row["count"],
                latest_item_at=_iso(row["newest"]),
                last_run_status=row["run"][0] if row["run"] else None,
                last_run_completed_at=_iso(row["run"][1]) if row["run"] else None,
            ).model_dump()
            if self._served(matcher, record, []):
                sources.append(record)
        return {"sources": sources}

    def _entry(self, entry: Any, matcher: Matcher) -> dict | None:
        if not isinstance(entry, dict):
            return None
        hosts = self._settings.short_link_hosts
        source = entry.get("source")
        source = source if isinstance(source, str) else ""
        if source and is_short_link(source, hosts):
            self._record(False)
            return None
        record = DigestEntryOut(
            title=self._cut(entry.get("title") if isinstance(entry.get("title"), str) else "")
            or "",
            source=source,
            summary=self._cut(entry.get("summary") if isinstance(entry.get("summary"), str) else "")
            or "",
            action=self._cut(entry.get("action") if isinstance(entry.get("action"), str) else "")
            or "",
            sources=[
                url for url in _strings(entry.get("sources")) if not is_short_link(url, hosts)
            ],
        ).model_dump()
        texts = [record["title"], record["summary"], record["action"]]
        return record if self._served(matcher, record, texts) else None

    def get_digest(self, matcher: Matcher, digest_id: int | str | None = None) -> dict:
        query = select(
            Digest.id,
            Digest.period_start,
            Digest.period_end,
            Digest.content_json,
            Digest.generated_at,
        )
        if digest_id is None:
            query = query.order_by(Digest.generated_at.desc(), Digest.id.desc()).limit(1)
        else:
            query = query.where(Digest.id == id_param(digest_id))
        with self._engine.connect() as connection:
            row = connection.execute(query).first()
        if row is None:
            raise ApiError("not_found")
        sections = row.content_json if isinstance(row.content_json, dict) else {}
        entries = [
            entry
            for section in sections.values()
            if isinstance(section, list)
            for entry in (self._entry(candidate, matcher) for candidate in section)
            if entry
        ]
        return DigestOut(
            id=row.id,
            period_start=_iso(row.period_start) or "",
            period_end=_iso(row.period_end) or "",
            generated_at=_iso(row.generated_at) or "",
            entries=entries,
        ).model_dump()

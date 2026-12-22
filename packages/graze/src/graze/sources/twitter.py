"""Schema-resilient X/Twitter GraphQL parser and SourceAdapter."""

from __future__ import annotations

from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import quote_plus

from graze.sources.base import (
    ProfileSummary,
    SourceItem,
    extract_employer_cues,
    extract_github_repos,
    extract_urls,
)
from graze.ui_map import InterfaceDriftError, UIMap, prune_axtree

SUPPORTED_OPERATIONS = frozenset(
    {"HomeTimeline", "SearchTimeline", "TweetDetail", "Bookmarks", "Following"}
)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _parse_twitter_timestamp(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)
    except (TypeError, ValueError):
        pass
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)
    except ValueError:
        return None


def _unwrap_tweet_result(node: Any) -> dict[str, Any]:
    current = _as_dict(node)
    if current.get("__typename") == "TweetWithVisibilityResults" and isinstance(
        current.get("tweet"), dict
    ):
        current = current["tweet"]
    if isinstance(current.get("result"), dict):
        return _unwrap_tweet_result(current["result"])
    return current


def _extract_user_fields(user_result: dict[str, Any]) -> dict[str, Any]:
    unwrapped = user_result
    if isinstance(unwrapped.get("result"), dict):
        unwrapped = unwrapped["result"]
    core = _as_dict(unwrapped.get("core"))
    legacy = _as_dict(unwrapped.get("legacy"))
    profile_bio = _as_dict(unwrapped.get("profile_bio"))

    handle = str(core.get("screen_name") or legacy.get("screen_name") or "").strip()
    display_name = str(core.get("name") or legacy.get("name") or handle).strip()
    user_id = str(unwrapped.get("rest_id") or legacy.get("id_str") or "").strip()
    bio = str(profile_bio.get("description") or legacy.get("description") or "").strip()
    followers_count = int(legacy.get("followers_count") or 0)
    following_count = int(legacy.get("friends_count") or legacy.get("following_count") or 0)

    return {
        "handle": handle,
        "display_name": display_name,
        "user_id": user_id,
        "bio": bio,
        "followers_count": followers_count,
        "following_count": following_count,
    }


def _extract_article_data(tweet: dict[str, Any]) -> dict[str, str]:
    article_container = _as_dict(tweet.get("article"))
    article_results = _as_dict(
        article_container.get("article_results") or tweet.get("article_results")
    )
    article = _as_dict(article_results.get("result"))
    if not article:
        return {}
    title = str(article.get("title") or "").strip()
    preview = str(
        article.get("plain_text")
        or article.get("preview_text")
        or _as_dict(article.get("content_state")).get("text")
        or ""
    ).strip()
    article_id = str(article.get("rest_id") or article.get("id") or "").strip()
    url = str(article.get("url") or "").strip()
    return {
        "article_id": article_id,
        "title": title,
        "text": preview,
        "url": url,
    }


def _collect_tweet_links(tweet: dict[str, Any], text: str) -> list[str]:
    seen: set[str] = set()
    links: list[str] = []

    def _add(candidate: Any) -> None:
        if not isinstance(candidate, str):
            return
        cleaned = candidate.strip()
        if not cleaned or cleaned.startswith("https://t.co/"):
            return
        if cleaned.startswith(("http://", "https://")) and cleaned not in seen:
            seen.add(cleaned)
            links.append(cleaned)

    legacy = _as_dict(tweet.get("legacy"))
    entities = _as_dict(legacy.get("entities"))
    for url_obj in _as_list(entities.get("urls")):
        if isinstance(url_obj, dict):
            _add(url_obj.get("expanded_url") or url_obj.get("unwound_url") or url_obj.get("url"))

    note_result = _as_dict(_as_dict(tweet.get("note_tweet")).get("note_tweet_results")).get(
        "result"
    )
    note_entities = _as_dict(_as_dict(note_result).get("entity_set"))
    for url_obj in _as_list(note_entities.get("urls")):
        if isinstance(url_obj, dict):
            _add(url_obj.get("expanded_url") or url_obj.get("url"))

    card_legacy = _as_dict(_as_dict(tweet.get("card")).get("legacy"))
    for binding in _as_list(card_legacy.get("binding_values")):
        if isinstance(binding, dict):
            val = _as_dict(binding.get("value"))
            if binding.get("key") in {"card_url", "vanity_url", "website_url"}:
                _add(val.get("string_value"))

    for found in extract_urls(text):
        _add(found)

    return links


def _tweet_to_item(
    tweet_node: dict[str, Any],
    *,
    operation: str = "",
    profile_id: str = "",
    default_parent_id: str | None = None,
) -> SourceItem | None:
    tweet = _unwrap_tweet_result(tweet_node)
    if not tweet or tweet.get("__typename") == "TweetTombstone":
        return None

    legacy = _as_dict(tweet.get("legacy"))
    rest_id = str(tweet.get("rest_id") or legacy.get("id_str") or "").strip()
    if not rest_id:
        return None

    user_result = _as_dict(_as_dict(tweet.get("core")).get("user_results"))
    user_info = _extract_user_fields(user_result)
    handle = user_info["handle"]
    display_name = user_info["display_name"]

    note_result = _as_dict(
        _as_dict(_as_dict(tweet.get("note_tweet")).get("note_tweet_results")).get("result")
    )
    text = str(note_result.get("text") or legacy.get("full_text") or "").strip()

    article = _extract_article_data(tweet)
    item_type = "post"
    title = ""
    if article:
        item_type = "article"
        title = article["title"]
        if article["text"] and article["text"] not in text:
            text = f"{text}\n\n{article['text']}".strip() if text else article["text"]

    in_reply_to = legacy.get("in_reply_to_status_id_str")
    parent_id = str(in_reply_to).strip() if in_reply_to else default_parent_id
    if parent_id and item_type == "post":
        item_type = "reply"

    url = article.get("url") or (
        f"https://x.com/{handle}/status/{rest_id}"
        if handle
        else f"https://x.com/i/status/{rest_id}"
    )
    links = _collect_tweet_links(tweet, text)
    if article.get("url") and article["url"] not in links:
        links.append(article["url"])
    github_repos = extract_github_repos(links)

    hashtags = [
        str(tag.get("text")).strip()
        for tag in _as_list(_as_dict(legacy.get("entities")).get("hashtags"))
        if isinstance(tag, dict) and tag.get("text")
    ]

    favorites = int(legacy.get("favorite_count") or 0)
    retweets = int(legacy.get("retweet_count") or 0)
    replies = int(legacy.get("reply_count") or 0)
    bookmarks = int(legacy.get("bookmark_count") or 0)
    views_raw = _as_dict(tweet.get("views")).get("count")
    views = int(views_raw) if str(views_raw or "").isdigit() else 0

    engagement = favorites + (retweets * 2) + (replies * 1.5) + (bookmarks * 2)
    score = round(min(1.0, engagement / 500.0), 4) if engagement > 0 else 0.0

    metadata: dict[str, Any] = {
        "operation": operation,
        "favorite_count": favorites,
        "retweet_count": retweets,
        "reply_count": replies,
        "bookmark_count": bookmarks,
        "views_count": views,
        "author_user_id": user_info["user_id"],
        "github_repos": github_repos,
    }
    if article:
        metadata["article_id"] = article["article_id"]

    return SourceItem(
        source="twitter",
        external_id=rest_id,
        url=url,
        title=title or text[:100],
        text=text,
        author=display_name,
        author_handle=handle,
        published_at=_parse_twitter_timestamp(legacy.get("created_at")),
        score=score,
        topics=hashtags,
        links=links,
        parent_id=parent_id,
        item_type=item_type,
        profile_id=profile_id,
        metadata=metadata,
    )


def _walk_for_key(obj: Any, target_key: str) -> list[Any]:
    found: list[Any] = []
    if isinstance(obj, dict):
        if target_key in obj:
            found.append(obj[target_key])
        for value in obj.values():
            found.extend(_walk_for_key(value, target_key))
    elif isinstance(obj, list):
        for element in obj:
            found.extend(_walk_for_key(element, target_key))
    return found


class TwitterAdapter:
    source_name = "twitter"

    def __init__(
        self,
        *,
        driver: Any | None = None,
        profile_id: str = "",
        ui_map: UIMap | None = None,
    ) -> None:
        self._driver = driver
        self._profile_id = profile_id
        self._ui_map = ui_map or UIMap()

    def parse_graphql_payload(
        self,
        payload: dict[str, Any],
        *,
        operation: str = "",
        profile_id: str | None = None,
    ) -> list[SourceItem]:
        effective_profile = self._profile_id if profile_id is None else profile_id
        tweet_nodes = _walk_for_key(payload, "tweet_results")
        items: list[SourceItem] = []
        seen_ids: set[str] = set()
        root_id: str | None = None

        for node in tweet_nodes:
            default_parent = root_id if operation == "TweetDetail" and root_id else None
            item = _tweet_to_item(
                node,
                operation=operation,
                profile_id=effective_profile,
                default_parent_id=default_parent,
            )
            if item is None or item.external_id in seen_ids:
                continue
            if root_id is None and operation == "TweetDetail":
                root_id = item.external_id
                item.parent_id = None
                if item.item_type == "reply":
                    item.item_type = "post"
            seen_ids.add(item.external_id)
            items.append(item)
        return items

    def parse_following_payload(self, payload: dict[str, Any]) -> list[ProfileSummary]:
        user_nodes = _walk_for_key(payload, "user_results")
        profiles: list[ProfileSummary] = []
        seen: set[str] = set()
        for node in user_nodes:
            info = _extract_user_fields(_as_dict(node))
            handle = info["handle"]
            if not handle or handle.lower() in seen:
                continue
            seen.add(handle.lower())
            profiles.append(
                ProfileSummary(
                    source=self.source_name,
                    handle=handle,
                    display_name=info["display_name"],
                    user_id=info["user_id"],
                    bio=info["bio"],
                    employer_cues=extract_employer_cues(info["bio"]),
                    url=f"https://x.com/{handle}",
                    followers_count=info["followers_count"],
                    following_count=info["following_count"],
                )
            )
        return profiles

    def parse_profile_payload(
        self,
        payload: dict[str, Any],
        *,
        recent_items: list[SourceItem] | None = None,
        following_handles: list[str] | None = None,
    ) -> ProfileSummary:
        user_nodes = _walk_for_key(payload, "user_results")
        if user_nodes:
            info = _extract_user_fields(_as_dict(user_nodes[0]))
        else:
            info = _extract_user_fields(_as_dict(payload))
        handle = info["handle"]
        return ProfileSummary(
            source=self.source_name,
            handle=handle,
            display_name=info["display_name"],
            user_id=info["user_id"],
            bio=info["bio"],
            employer_cues=extract_employer_cues(info["bio"]),
            url=f"https://x.com/{handle}" if handle else "",
            followers_count=info["followers_count"],
            following_count=info["following_count"],
            following_handles=list(following_handles or []),
            recent_items=list(recent_items or []),
        )

    async def _capture(self, url: str, operations: tuple[str, ...]) -> list[dict[str, Any]]:
        if self._driver is None:
            return []
        if hasattr(self._driver, "capture_graphql"):
            return await self._driver.capture_graphql(url, operations=operations)
        if hasattr(self._driver, "navigate_and_capture"):
            return await self._driver.navigate_and_capture(url, operations=operations)
        return []

    async def _check_interface_drift(self, *, intent: str, page_url: str) -> None:
        if self._driver is None:
            return
        query_selector = getattr(self._driver, "query_selector", None)
        get_axtree = getattr(self._driver, "get_axtree", None)
        if query_selector is None or get_axtree is None:
            return
        resolution = await self._ui_map.resolve(
            intent,
            query_selector=query_selector,
            get_axtree=get_axtree,
        )
        if resolution.found:
            return
        raw_tree = await get_axtree()
        pruned_tree = prune_axtree(raw_tree)
        screenshot_bytes: bytes | None = None
        capture_screenshot = getattr(self._driver, "capture_screenshot", None)
        if capture_screenshot is not None:
            raw_shot = await capture_screenshot()
            if isinstance(raw_shot, bytes) and raw_shot:
                screenshot_bytes = raw_shot
        raise InterfaceDriftError(
            source=self.source_name,
            intent=intent,
            reason=f"Interface drift detected for {self.source_name} intent '{intent}'",
            axtree=pruned_tree,
            screenshot_bytes=screenshot_bytes,
            page_url=page_url,
            metadata={"profile_id": self._profile_id},
        )

    async def fetch_feed(
        self,
        *,
        limit: int = 50,
        cursor: str | None = None,
        payloads: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> list[SourceItem]:
        feed_url = "https://x.com/home"
        captured = (
            payloads
            if payloads is not None
            else await self._capture(feed_url, ("HomeTimeline", "Bookmarks"))
        )
        if payloads is None and not captured:
            await self._check_interface_drift(intent="tweet_article", page_url=feed_url)
        items: list[SourceItem] = []
        seen: set[str] = set()
        for payload in captured:
            op = str(payload.get("_operation") or "HomeTimeline")
            for item in self.parse_graphql_payload(payload, operation=op):
                if item.external_id not in seen:
                    seen.add(item.external_id)
                    items.append(item)
                    if len(items) >= limit:
                        return items
        return items

    async def search(
        self,
        query: str,
        *,
        limit: int = 50,
        payloads: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> list[SourceItem]:
        search_url = f"https://x.com/search?q={quote_plus(query)}&src=typed_query&f=live"
        captured = (
            payloads
            if payloads is not None
            else await self._capture(search_url, ("SearchTimeline",))
        )
        if payloads is None and not captured:
            await self._check_interface_drift(intent="search_input", page_url=search_url)
        items: list[SourceItem] = []
        seen: set[str] = set()
        for payload in captured:
            for item in self.parse_graphql_payload(payload, operation="SearchTimeline"):
                if item.external_id not in seen:
                    seen.add(item.external_id)
                    items.append(item)
                    if len(items) >= limit:
                        return items
        return items

    async def fetch_thread(
        self,
        item_id: str,
        *,
        limit: int = 50,
        payloads: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> list[SourceItem]:
        thread_url = f"https://x.com/i/status/{item_id}"
        captured = (
            payloads if payloads is not None else await self._capture(thread_url, ("TweetDetail",))
        )
        if payloads is None and not captured:
            await self._check_interface_drift(intent="tweet_article", page_url=thread_url)
        items: list[SourceItem] = []
        seen: set[str] = set()
        for payload in captured:
            for item in self.parse_graphql_payload(payload, operation="TweetDetail"):
                if item.external_id not in seen:
                    seen.add(item.external_id)
                    items.append(item)
                    if len(items) >= limit:
                        return items
        return items

    async def fetch_profile(
        self,
        handle: str,
        *,
        limit: int = 20,
        profile_payload: dict[str, Any] | None = None,
        following_payload: dict[str, Any] | None = None,
        timeline_payloads: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> ProfileSummary:
        clean_handle = handle.lstrip("@").strip()
        recent_items: list[SourceItem] = []
        if timeline_payloads:
            for payload in timeline_payloads:
                recent_items.extend(self.parse_graphql_payload(payload, operation="UserTweets"))
        following_profiles = (
            self.parse_following_payload(following_payload) if following_payload else []
        )
        following_handles = [profile.handle for profile in following_profiles]

        if profile_payload is not None:
            summary = self.parse_profile_payload(
                profile_payload,
                recent_items=recent_items[:limit],
                following_handles=following_handles,
            )
            if not summary.handle:
                summary.handle = clean_handle
                summary.url = f"https://x.com/{clean_handle}"
            return summary

        captured = await self._capture(
            f"https://x.com/{clean_handle}",
            ("UserByScreenName", "UserTweets", "Following"),
        )
        if captured:
            for payload in captured:
                recent_items.extend(self.parse_graphql_payload(payload, operation="UserTweets"))
                for followed in self.parse_following_payload(payload):
                    if followed.handle not in following_handles:
                        following_handles.append(followed.handle)
            summary = self.parse_profile_payload(
                captured[0],
                recent_items=recent_items[:limit],
                following_handles=following_handles,
            )
            if not summary.handle:
                summary.handle = clean_handle
                summary.url = f"https://x.com/{clean_handle}"
            return summary

        return ProfileSummary(
            source=self.source_name,
            handle=clean_handle,
            display_name=clean_handle,
            url=f"https://x.com/{clean_handle}",
            recent_items=recent_items[:limit],
            following_handles=following_handles,
        )

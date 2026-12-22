"""Tests for graze source adapters, exploration patterns, topic providers, and account actions."""

from __future__ import annotations

import asyncio
import io
import json
import struct
from pathlib import Path
from typing import Any

import httpx
import pytest

from graze.actions import (
    ActionRequest,
    ChromeBookmarksSink,
    InMemoryActionStore,
    NativeMessagingHost,
    SqliteBookmarkQueue,
    TwitterActionExecutor,
    read_native_message,
    write_native_message,
)
from graze.patterns import (
    BreadthPattern,
    ChatSessionTopicProvider,
    CompositeTopicProvider,
    DepthPattern,
    DynamicTopicDiscoverer,
    MemoryTopicProvider,
    ProfilePattern,
    RumenGraphTopicProvider,
    StaticTopicProvider,
    TopicSeed,
)
from graze.sources import (
    BlueskyAdapter,
    GoogleNewsAdapter,
    HackerNewsAdapter,
    ProfileSummary,
    RedditAdapter,
    RssAdapter,
    SourceItem,
    TwitterAdapter,
    slice_query,
)


class FakeFetcher:
    def __init__(
        self,
        *,
        text_routes: dict[str, str] | None = None,
        json_routes: dict[str, Any] | None = None,
        failing_substrings: tuple[str, ...] = (),
    ) -> None:
        self._text_routes = dict(text_routes or {})
        self._json_routes = dict(json_routes or {})
        self._failing = failing_substrings
        self.requested_urls: list[str] = []

    async def get_text(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> str:
        self.requested_urls.append(url)
        for bad in self._failing:
            if bad in url:
                raise RuntimeError(f"simulated failure for {url}")
        for key, value in self._text_routes.items():
            if key in url:
                return value
        raise KeyError(f"no text route for {url}")

    async def get_json(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        self.requested_urls.append(url)
        for bad in self._failing:
            if bad in url:
                raise RuntimeError(f"simulated failure for {url}")
        for key, value in self._json_routes.items():
            if key in url:
                return value
        raise KeyError(f"no json route for {url}")


class FakeSourceAdapter:
    source_name = "twitter"

    def __init__(
        self,
        *,
        feed_items: list[SourceItem] | None = None,
        search_map: dict[str, list[SourceItem]] | None = None,
        threads: dict[str, list[SourceItem]] | None = None,
        profiles: dict[str, ProfileSummary] | None = None,
    ) -> None:
        self._feed_items = list(feed_items or [])
        self._search_map = dict(search_map or {})
        self._threads = dict(threads or {})
        self._profiles = dict(profiles or {})
        self.searches: list[str] = []

    async def fetch_feed(
        self,
        *,
        limit: int = 50,
        cursor: str | None = None,
        **kwargs: Any,
    ) -> list[SourceItem]:
        return self._feed_items[:limit]

    async def search(
        self,
        query: str,
        *,
        limit: int = 50,
        **kwargs: Any,
    ) -> list[SourceItem]:
        self.searches.append(query)
        return self._search_map.get(query, [])[:limit]

    async def fetch_thread(
        self,
        item_id: str,
        *,
        limit: int = 50,
        **kwargs: Any,
    ) -> list[SourceItem]:
        return self._threads.get(item_id, [])[:limit]

    async def fetch_profile(
        self,
        handle: str,
        *,
        limit: int = 20,
        **kwargs: Any,
    ) -> ProfileSummary:
        return self._profiles.get(
            handle,
            ProfileSummary(source=self.source_name, handle=handle, display_name=handle),
        )


def test_twitter_graphql_payload_with_modern_and_legacy_user_when_parsed_then_extracts_all() -> (
    None
):
    payload = {
        "data": {
            "home": {
                "home_timeline_urt": {
                    "instructions": [
                        {
                            "type": "TimelineAddEntries",
                            "entries": [
                                {
                                    "content": {
                                        "itemContent": {
                                            "tweet_results": {
                                                "result": {
                                                    "__typename": "Tweet",
                                                    "rest_id": "1001",
                                                    "core": {
                                                        "user_results": {
                                                            "result": {
                                                                "rest_id": "u1",
                                                                "core": {
                                                                    "screen_name": "dev_core",
                                                                    "name": "Dev Core",
                                                                },
                                                                "legacy": {
                                                                    "followers_count": 4200,
                                                                },
                                                            }
                                                        }
                                                    },
                                                    "legacy": {
                                                        "full_text": "Check out this repo https://t.co/abc #agents",
                                                        "created_at": "Wed Dec 16 08:00:00 +0000 2026",
                                                        "favorite_count": 120,
                                                        "retweet_count": 30,
                                                        "reply_count": 10,
                                                        "bookmark_count": 40,
                                                        "entities": {
                                                            "urls": [
                                                                {
                                                                    "url": "https://t.co/abc",
                                                                    "expanded_url": "https://github.com/example-org/agent-kit",
                                                                }
                                                            ],
                                                            "hashtags": [{"text": "agents"}],
                                                        },
                                                    },
                                                }
                                            }
                                        }
                                    }
                                },
                                {
                                    "content": {
                                        "itemContent": {
                                            "tweet_results": {
                                                "result": {
                                                    "__typename": "TweetWithVisibilityResults",
                                                    "tweet": {
                                                        "rest_id": "1002",
                                                        "core": {
                                                            "user_results": {
                                                                "result": {
                                                                    "rest_id": "u2",
                                                                    "legacy": {
                                                                        "screen_name": "legacy_writer",
                                                                        "name": "Legacy Writer",
                                                                    },
                                                                }
                                                            }
                                                        },
                                                        "article": {
                                                            "article_results": {
                                                                "result": {
                                                                    "rest_id": "art-99",
                                                                    "title": "Deep Dive into Local Agents",
                                                                    "preview_text": "Full architectural notes on local execution.",
                                                                    "url": "https://x.com/i/article/art-99",
                                                                }
                                                            }
                                                        },
                                                        "legacy": {
                                                            "full_text": "Published a new X Article.",
                                                            "favorite_count": 80,
                                                        },
                                                    },
                                                }
                                            }
                                        }
                                    }
                                },
                            ],
                        }
                    ]
                }
            }
        }
    }

    adapter = TwitterAdapter(profile_id="account_a")
    items = adapter.parse_graphql_payload(payload, operation="HomeTimeline")

    assert len(items) == 2
    first, second = items
    assert first.external_id == "1001"
    assert first.author_handle == "dev_core"
    assert first.author == "Dev Core"
    assert first.profile_id == "account_a"
    assert "https://github.com/example-org/agent-kit" in first.links
    assert first.metadata["github_repos"] == ["example-org/agent-kit"]
    assert first.topics == ["agents"]

    assert second.external_id == "1002"
    assert second.author_handle == "legacy_writer"
    assert second.item_type == "article"
    assert second.title == "Deep Dive into Local Agents"
    assert "Full architectural notes" in second.text
    assert second.metadata["article_id"] == "art-99"


def test_twitter_detail_and_following_payloads_when_parsed_then_extract_replies_and_profiles() -> (
    None
):
    detail_payload = {
        "data": {
            "threaded_conversation_with_injections_v2": {
                "instructions": [
                    {
                        "entries": [
                            {
                                "content": {
                                    "itemContent": {
                                        "tweet_results": {
                                            "result": {
                                                "rest_id": "2001",
                                                "core": {
                                                    "user_results": {
                                                        "result": {
                                                            "core": {"screen_name": "author_one"}
                                                        }
                                                    }
                                                },
                                                "legacy": {"full_text": "Root thread post"},
                                            }
                                        }
                                    }
                                }
                            },
                            {
                                "content": {
                                    "items": [
                                        {
                                            "item": {
                                                "itemContent": {
                                                    "tweet_results": {
                                                        "result": {
                                                            "rest_id": "2002",
                                                            "core": {
                                                                "user_results": {
                                                                    "result": {
                                                                        "legacy": {
                                                                            "screen_name": "commenter_two"
                                                                        }
                                                                    }
                                                                }
                                                            },
                                                            "legacy": {
                                                                "full_text": "Great point, see https://github.com/acme/tool",
                                                                "in_reply_to_status_id_str": "2001",
                                                            },
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    ]
                                }
                            },
                        ]
                    }
                ]
            }
        }
    }
    following_payload = {
        "data": {
            "user": {
                "result": {
                    "timeline": {
                        "instructions": [
                            {
                                "entries": [
                                    {
                                        "content": {
                                            "itemContent": {
                                                "user_results": {
                                                    "result": {
                                                        "rest_id": "u99",
                                                        "core": {
                                                            "screen_name": "systems_builder",
                                                            "name": "Systems Builder",
                                                        },
                                                        "legacy": {
                                                            "description": "Engineer at AcmeLabs working on distributed storage.",
                                                            "followers_count": 900,
                                                            "friends_count": 120,
                                                        },
                                                    }
                                                }
                                            }
                                        }
                                    }
                                ]
                            }
                        ]
                    }
                }
            }
        }
    }

    adapter = TwitterAdapter()
    thread = adapter.parse_graphql_payload(detail_payload, operation="TweetDetail")
    assert len(thread) == 2
    assert thread[0].item_type == "post"
    assert thread[0].parent_id is None
    assert thread[1].item_type == "reply"
    assert thread[1].parent_id == "2001"
    assert thread[1].metadata["github_repos"] == ["acme/tool"]

    following = adapter.parse_following_payload(following_payload)
    assert len(following) == 1
    assert following[0].handle == "systems_builder"
    assert "AcmeLabs" in following[0].employer_cues


def test_google_news_long_query_when_searched_then_slices_and_parses_rss() -> None:
    slices = slice_query("one two three four five six seven eight", max_terms=4)
    assert slices == ["one two three four", "five six seven eight"]

    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Google News</title>
      <item>
        <title>Open Source Agent Runtime Launches</title>
        <link>https://news.example.com/article-1</link>
        <guid>gn-1</guid>
        <pubDate>Wed, 16 Dec 2026 07:00:00 GMT</pubDate>
        <description>&lt;a href="https://github.com/open-org/runtime"&gt;Runtime&lt;/a&gt; release details.</description>
        <source url="https://news.example.com">Example Tech</source>
      </item>
    </channel></rss>
    """
    fetcher = FakeFetcher(text_routes={"news.google.com/rss/search": rss_xml})
    adapter = GoogleNewsAdapter(fetcher=fetcher)
    items = asyncio.run(adapter.search("one two three four five six seven eight", limit=10))

    assert len(fetcher.requested_urls) == 2
    assert len(items) == 1
    assert items[0].source == "google_news"
    assert items[0].author == "Example Tech"
    assert items[0].metadata["github_repos"] == ["open-org/runtime"]


def test_hacker_news_algolia_and_firebase_when_queried_then_returns_items_and_thread() -> None:
    algolia_payload = {
        "hits": [
            {
                "objectID": "42001",
                "title": "Show HN: Local Graph Explorer",
                "url": "https://github.com/builder/graph-explorer",
                "author": "builder_hn",
                "points": 180,
                "num_comments": 45,
                "created_at_i": 1765872000,
                "_tags": ["story", "show_hn"],
            }
        ]
    }
    fetcher = FakeFetcher(
        json_routes={
            "hn.algolia.com": algolia_payload,
            "/item/42001.json": {
                "id": 42001,
                "type": "story",
                "by": "builder_hn",
                "title": "Show HN: Local Graph Explorer",
                "url": "https://github.com/builder/graph-explorer",
                "score": 180,
                "descendants": 1,
                "kids": [42002],
                "time": 1765872000,
            },
            "/item/42002.json": {
                "id": 42002,
                "type": "comment",
                "by": "reviewer_hn",
                "parent": 42001,
                "text": "Nice work! Check https://docs.example.com/guide",
                "time": 1765872600,
            },
        }
    )
    adapter = HackerNewsAdapter(fetcher=fetcher)

    search_results = asyncio.run(adapter.search("graph explorer"))
    assert len(search_results) == 1
    assert search_results[0].external_id == "42001"
    assert search_results[0].metadata["github_repos"] == ["builder/graph-explorer"]

    thread = asyncio.run(adapter.fetch_thread("42001"))
    assert len(thread) == 2
    assert thread[0].item_type == "post"
    assert thread[1].item_type == "reply"
    assert thread[1].parent_id == "42001"


def test_rss_bluesky_and_reddit_adapters_when_parsed_then_handle_normal_and_degraded_paths() -> (
    None
):
    atom_xml = """<?xml version="1.0" encoding="utf-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <title>Engineering Feed</title>
      <entry>
        <id>tag:example.com,2026:1</id>
        <title>Distributed Caching Patterns</title>
        <link href="https://blog.example.com/caching" />
        <summary>Practical notes on distributed caching and consistency.</summary>
        <author><name>Ada</name></author>
      </entry>
    </feed>
    """
    rss_adapter = RssAdapter(
        feed_urls=["https://blog.example.com/atom.xml"],
        fetcher=FakeFetcher(text_routes={"atom.xml": atom_xml}),
    )
    rss_hits = asyncio.run(rss_adapter.search("distributed caching"))
    assert len(rss_hits) == 1
    assert rss_hits[0].source == "rss"
    assert rss_hits[0].author == "Ada"

    bsky_payload = {
        "posts": [
            {
                "uri": "at://did:plc:abc123/app.bsky.feed.post/3kxyz",
                "cid": "bafy123",
                "author": {"handle": "alice.bsky.social", "displayName": "Alice"},
                "record": {
                    "text": "Shipping a new SQLite vector index today!",
                    "createdAt": "2026-12-16T07:30:00Z",
                },
                "embed": {
                    "$type": "app.bsky.embed.external#view",
                    "external": {"uri": "https://github.com/alice/sqlite-vec-demo"},
                },
                "likeCount": 42,
                "repostCount": 9,
                "replyCount": 4,
            }
        ]
    }
    bsky_adapter = BlueskyAdapter(
        fetcher=FakeFetcher(json_routes={"app.bsky.feed.searchPosts": bsky_payload})
    )
    bsky_hits = asyncio.run(bsky_adapter.search("sqlite"))
    assert len(bsky_hits) == 1
    assert bsky_hits[0].url == "https://bsky.app/profile/alice.bsky.social/post/3kxyz"
    assert bsky_hits[0].metadata["github_repos"] == ["alice/sqlite-vec-demo"]

    reddit_rss = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>t3_abc12</id>
        <title>Benchmarking Local LLMs on Linux</title>
        <link href="https://www.reddit.com/r/LocalLLaMA/comments/abc12/bench/" />
        <content type="html">Results at https://github.com/bench-org/llm-bench</content>
        <author><name>/u/benchmarker</name></author>
      </entry>
    </feed>
    """
    reddit_fallback = RedditAdapter(
        subreddits=["LocalLLaMA"],
        fetcher=FakeFetcher(
            text_routes={".rss": reddit_rss},
            failing_substrings=(".json",),
        ),
    )
    reddit_items = asyncio.run(reddit_fallback.fetch_feed(limit=10))
    assert len(reddit_items) == 1
    assert reddit_items[0].source == "reddit"
    assert reddit_items[0].metadata["github_repos"] == ["bench-org/llm-bench"]

    reddit_offline = RedditAdapter(
        subreddits=["LocalLLaMA"],
        fetcher=FakeFetcher(failing_substrings=("reddit.com",)),
    )
    assert asyncio.run(reddit_offline.fetch_feed(limit=5)) == []


def test_topic_providers_when_queried_then_extract_seeds_and_degrade_gracefully(
    tmp_path: Path,
) -> None:
    static = StaticTopicProvider(["AI agents", "distributed systems", "ai agents"])
    static_seeds = asyncio.run(static.get_topics())
    assert [s.term for s in static_seeds] == ["AI agents", "distributed systems"]

    def _rumen_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/items":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "tags": ["retrieval augmented generation"],
                            "entities": [{"id": "ent-1", "name": "SQLite"}],
                        }
                    ]
                },
            )
        if request.url.path == "/v1/entities/ent-1/neighbours":
            return httpx.Response(
                200,
                json={"neighbours": [{"name": "Knowledge Graph"}]},
            )
        return httpx.Response(404, json={"error": "not_found"})

    rumen_ok = RumenGraphTopicProvider(transport=httpx.MockTransport(_rumen_handler))
    rumen_seeds = asyncio.run(rumen_ok.get_topics())
    rumen_terms = {s.term for s in rumen_seeds}
    assert {"Knowledge Graph", "SQLite", "retrieval augmented generation"} <= rumen_terms

    rumen_missing = RumenGraphTopicProvider(socket_path=tmp_path / "missing.sock")
    assert asyncio.run(rumen_missing.get_topics()) == []

    for status_code in (403, 503):
        denied_transport = httpx.MockTransport(
            lambda _req, code=status_code: httpx.Response(code, json={"error": "denied"})
        )
        rumen_denied = RumenGraphTopicProvider(transport=denied_transport)
        assert asyncio.run(rumen_denied.get_topics()) == []

    mem_dir = tmp_path / "memories"
    mem_dir.mkdir()
    (mem_dir / "notes.md").write_text(
        "# Browser Automation\nExploring **CDP interception** and #localfirst tooling.\n",
        encoding="utf-8",
    )
    mem_provider = MemoryTopicProvider([mem_dir, tmp_path / "does_not_exist.md"])
    mem_terms = {s.term for s in asyncio.run(mem_provider.get_topics())}
    assert "Browser Automation" in mem_terms
    assert "CDP interception" in mem_terms
    assert "localfirst" in mem_terms

    session_file = tmp_path / "session.jsonl"
    session_lines = [
        json.dumps({"role": "user", "content": "Let us design agentic workflows for #devtools."}),
        json.dumps(
            {"role": "assistant", "content": "Building agentic workflows with clean queues."}
        ),
    ]
    session_file.write_text("\n".join(session_lines) + "\n", encoding="utf-8")
    chat_provider = ChatSessionTopicProvider([session_file], min_count=2)
    chat_terms = {s.term for s in asyncio.run(chat_provider.get_topics())}
    assert "agentic workflows" in chat_terms
    assert "devtools" in chat_terms

    composite = CompositeTopicProvider([static, rumen_ok, mem_provider, chat_provider])
    merged = asyncio.run(composite.get_topics(limit=20))
    assert len(merged) >= 5

    discoverer = DynamicTopicDiscoverer(min_frequency=2)
    discovered = discoverer.discover(
        [
            SourceItem(
                source="twitter",
                external_id="1",
                url="https://x.com/a/status/1",
                title="Local inference benchmark",
                text="Testing local inference with https://github.com/open/fast-llm #quantization",
                links=["https://github.com/open/fast-llm"],
            ),
            SourceItem(
                source="twitter",
                external_id="2",
                url="https://x.com/b/status/2",
                title="More local inference results",
                text="Another run of local inference on desktop hardware.",
            ),
        ]
    )
    discovered_terms = {s.term for s in discovered}
    assert "open/fast-llm" in discovered_terms
    assert "local inference" in discovered_terms
    assert "quantization" in discovered_terms


def test_breadth_depth_and_profile_patterns_when_run_then_collect_items_leads_and_profiles() -> (
    None
):
    seed_post = SourceItem(
        source="twitter",
        external_id="t1",
        url="https://x.com/researcher/status/t1",
        title="New browser automation architecture",
        text="Published code at https://github.com/lab/browser-core and https://blog.lab.dev/post",
        author="Researcher",
        author_handle="researcher",
        score=0.9,
        links=["https://github.com/lab/browser-core", "https://blog.lab.dev/post"],
    )
    reply_post = SourceItem(
        source="twitter",
        external_id="t2",
        url="https://x.com/builder/status/t2",
        title="Follow-up benchmark",
        text="Benchmarked here: https://github.com/builder/bench-suite",
        author="Builder",
        author_handle="builder",
        score=0.7,
        parent_id="t1",
        item_type="reply",
        links=["https://github.com/builder/bench-suite"],
    )
    profile_post = SourceItem(
        source="twitter",
        external_id="t3",
        url="https://x.com/researcher/status/t3",
        title="Earlier paper notes",
        text="Notes on agentic retrieval.",
        author="Researcher",
        author_handle="researcher",
        score=0.6,
    )
    adapter = FakeSourceAdapter(
        feed_items=[seed_post],
        search_map={"AI agents": [seed_post, profile_post]},
        threads={"t1": [seed_post, reply_post]},
        profiles={
            "researcher": ProfileSummary(
                source="twitter",
                handle="researcher",
                display_name="Researcher",
                bio="Researcher at OpenLab building autonomous tools.",
                employer_cues=["OpenLab"],
                following_handles=["peer_dev", "infra_lead"],
                recent_items=[profile_post],
            )
        },
    )

    breadth = BreadthPattern(trending_queries=["AI agents"])
    breadth_res = asyncio.run(
        breadth.run(adapter, topics=[TopicSeed(term="AI agents", source="static")], max_items=10)
    )
    assert len(breadth_res.items) == 2
    assert breadth_res.stats["queries_run"] == 1

    depth = DepthPattern(min_score=0.7)
    depth_res = asyncio.run(depth.run(adapter, seed_items=[seed_post], max_items=10, max_depth=2))
    lead_urls = set(depth_res.leads_followed)
    assert "https://github.com/lab/browser-core" in lead_urls
    assert "https://blog.lab.dev/post" in lead_urls
    assert "https://github.com/builder/bench-suite" in lead_urls
    assert any(item.external_id == "t2" and item.parent_id == "t1" for item in depth_res.items)
    assert any(item.item_type == "lead_repo" for item in depth_res.items)

    profile = ProfilePattern(min_author_score=0.7)
    profile_res = asyncio.run(profile.run(adapter, seed_items=[seed_post], max_items=10))
    assert len(profile_res.profiles) == 1
    assert profile_res.leads_followed == ["peer_dev", "infra_lead"]
    assert "OpenLab" in profile_res.stats["employer_cues"]
    assert any(item.external_id == "t3" for item in profile_res.items)


def test_twitter_action_executor_when_dry_run_idempotent_or_over_budget_then_enforces_gates() -> (
    None
):
    store = InMemoryActionStore()
    executed_calls: list[tuple[str, str]] = []

    async def _on_follow(req: ActionRequest) -> None:
        executed_calls.append(("follow", req.target_id))

    async def _on_bookmark(req: ActionRequest) -> None:
        executed_calls.append(("bookmark", req.target_id))

    disabled = TwitterActionExecutor(
        store=store,
        dry_run=False,
        allow_follow=False,
        allow_bookmark=False,
        perform_follow=_on_follow,
        perform_bookmark=_on_bookmark,
    )
    res_disabled = asyncio.run(disabled.follow("target_user"))
    assert res_disabled.status == "skipped_disabled"
    assert executed_calls == []

    dry_runner = TwitterActionExecutor(
        store=store,
        dry_run=True,
        allow_follow=True,
        allow_bookmark=True,
        perform_follow=_on_follow,
        perform_bookmark=_on_bookmark,
    )
    res_dry = asyncio.run(dry_runner.bookmark("tweet-123"))
    assert res_dry.status == "dry_run"
    assert res_dry.dry_run is True
    assert executed_calls == []

    live = TwitterActionExecutor(
        store=store,
        dry_run=False,
        allow_follow=True,
        allow_bookmark=True,
        daily_follow_budget=1,
        daily_bookmark_budget=2,
        perform_follow=_on_follow,
        perform_bookmark=_on_bookmark,
    )
    first_follow = asyncio.run(live.follow("alice_dev", profile_id="account_a"))
    assert first_follow.status == "executed"
    assert executed_calls == [("follow", "alice_dev")]

    dup_follow = asyncio.run(live.follow("alice_dev", profile_id="account_a"))
    assert dup_follow.status == "skipped_duplicate"
    assert len(executed_calls) == 1

    over_budget = asyncio.run(live.follow("bob_dev", profile_id="account_a"))
    assert over_budget.status == "skipped_budget"
    assert len(executed_calls) == 1


def test_chrome_bookmarks_sink_and_native_messaging_host_when_used_then_export_and_ack(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "graze.db"
    export_html = tmp_path / "exports" / "chrome_bookmarks.html"
    queue = SqliteBookmarkQueue(db_path)
    sink = ChromeBookmarksSink(export_html, queue_store=queue, folder_name="graze")

    items = [
        SourceItem(
            source="github",
            external_id="g1",
            url="https://github.com/example/alpha",
            title='Alpha <Tools> & "Agents"',
        ),
        SourceItem(
            source="github",
            external_id="g2",
            url="https://github.com/example/beta",
            title="Beta Runner",
        ),
    ]
    summary = sink.export_items(items)
    assert summary["status"] == "exported"
    assert summary["exported"] == 2
    assert summary["enqueued"] == 2

    html_content = export_html.read_text(encoding="utf-8")
    assert "<!DOCTYPE NETSCAPE-Bookmark-file-1>" in html_content
    assert 'HREF="https://github.com/example/alpha"' in html_content
    assert "Alpha &lt;Tools&gt; &amp;" in html_content

    host = NativeMessagingHost(queue)
    in_buf = io.BytesIO()
    out_buf = io.BytesIO()
    write_native_message(in_buf, {"type": "pull", "limit": 10})
    in_buf.seek(0)

    assert host.serve_once(stdin=in_buf, stdout=out_buf) is True
    out_buf.seek(0)
    raw_len = struct.unpack("<I", out_buf.read(4))[0]
    assert raw_len > 0
    out_buf.seek(0)
    pull_reply = read_native_message(out_buf)
    assert pull_reply is not None
    assert pull_reply["type"] == "items"
    assert len(pull_reply["items"]) == 2

    ids_to_ack = [entry["id"] for entry in pull_reply["items"]]
    ack_in = io.BytesIO()
    ack_out = io.BytesIO()
    write_native_message(ack_in, {"type": "ack", "ids": ids_to_ack})
    ack_in.seek(0)
    assert host.serve_once(stdin=ack_in, stdout=ack_out) is True
    ack_out.seek(0)
    ack_reply = read_native_message(ack_out)
    assert ack_reply == {"type": "ack_ok", "acked": ids_to_ack}

    assert queue.pull_pending(limit=10) == []


def test_chrome_extension_manifest_when_loaded_then_declares_mv3_and_required_permissions() -> None:
    ext_dir = Path(__file__).resolve().parents[1] / "chrome-extension"
    manifest = json.loads((ext_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    assert set(manifest["permissions"]) >= {"bookmarks", "nativeMessaging", "alarms"}
    assert manifest["background"]["service_worker"] == "background.js"

    bg_script = (ext_dir / "background.js").read_text(encoding="utf-8")
    assert "sendNativeMessage" in bg_script
    assert "chrome.bookmarks.create" in bg_script
    assert '"ack"' in bg_script


def test_native_messaging_truncated_frame_when_read_then_raises_value_error() -> None:
    with pytest.raises(ValueError, match="truncated"):
        read_native_message(io.BytesIO(b"\x10\x00\x00\x00short"))

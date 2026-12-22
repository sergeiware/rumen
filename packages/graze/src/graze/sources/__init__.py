"""Source adapters for graze."""

from graze.sources.base import (
    HttpFetcher,
    HttpxFetcher,
    ProfileSummary,
    SourceAdapter,
    SourceItem,
    extract_employer_cues,
    extract_github_repos,
    extract_urls,
)
from graze.sources.bluesky import BlueskyAdapter
from graze.sources.google_news import GoogleNewsAdapter, slice_query
from graze.sources.hacker_news import HackerNewsAdapter
from graze.sources.reddit import RedditAdapter
from graze.sources.rss import RssAdapter
from graze.sources.twitter import TwitterAdapter

__all__ = [
    "BlueskyAdapter",
    "GoogleNewsAdapter",
    "HackerNewsAdapter",
    "HttpFetcher",
    "HttpxFetcher",
    "ProfileSummary",
    "RedditAdapter",
    "RssAdapter",
    "SourceAdapter",
    "SourceItem",
    "TwitterAdapter",
    "extract_employer_cues",
    "extract_github_repos",
    "extract_urls",
    "slice_query",
]

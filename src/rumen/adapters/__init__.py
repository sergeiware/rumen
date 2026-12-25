"""Source adapters — one per ingestion source (design Stage 1 / T-03).

Each adapter implements the ``SourceAdapter`` protocol: ``fetch_new(since)`` returns
new ``RawItem``s since the last high-water mark, ``source_name()`` names the source.
Adapters normalize; ``ingest.run_ingestion`` handles high-water-mark bookkeeping.
"""

from rumen.adapters.base import (
    ChangeSourceAdapter,
    RawItem,
    SourceAdapter,
    SourceChange,
)
from rumen.adapters.bookmarks import is_bookmarks_source
from rumen.adapters.chrome_reading_list import (
    ChromeReadingListAdapter,
    ChromeReadingListError,
)
from rumen.adapters.graze import GrazeAdapter
from rumen.adapters.spotify_podcasts import (
    SpotifyPodcastAdapter,
    SpotifyPodcastCacheError,
)
from rumen.adapters.x_sources import is_likes_source

__all__ = [
    "ChangeSourceAdapter",
    "ChromeReadingListAdapter",
    "ChromeReadingListError",
    "GrazeAdapter",
    "RawItem",
    "SourceAdapter",
    "SourceChange",
    "SpotifyPodcastAdapter",
    "SpotifyPodcastCacheError",
    "is_x_derived",
]


def is_x_derived(source: str) -> bool:
    return is_likes_source(source) or is_bookmarks_source(source)

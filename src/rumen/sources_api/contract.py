from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ApiError(Exception):
    def __init__(self, code: str, missing: tuple[str, ...] = ()) -> None:
        super().__init__(code)
        self.code = code
        self.missing = missing

    def payload(self) -> dict:
        if self.missing:
            return {"error": self.code, "missing": list(self.missing)}
        return {"error": self.code}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ItemOut(_Strict):
    id: int
    source: str
    title: str
    url: str
    author: str | None
    published_at: str
    category: str | None
    tags: list[str] = Field(default_factory=list)
    matched_keywords: list[str] = Field(default_factory=list)
    excerpt: str | None
    topic_entity_id: int | None

    def to_payload(self) -> dict:
        data = self.model_dump()
        if not data["tags"]:
            data.pop("tags")
        if not data["matched_keywords"]:
            data.pop("matched_keywords")
        return data


class CitationOut(_Strict):
    item_id: int
    format: str
    citation: str
    title: str
    authors: list[str]
    year: int
    doi_url: str
    citation_key: str
    venue: str | None

    def to_payload(self) -> dict:
        return self.model_dump()


class SearchPage(_Strict):
    items: list[ItemOut]
    next_cursor: str | None
    hint: str | None = None

    def to_payload(self) -> dict:
        data: dict = {
            "items": [item.to_payload() for item in self.items],
            "next_cursor": self.next_cursor,
        }
        if self.hint is not None:
            data["hint"] = self.hint
        return data


class SourceOut(_Strict):
    source: str
    kind: str
    item_count: int
    latest_item_at: str | None
    last_run_status: str | None
    last_run_completed_at: str | None


class SourcesPage(_Strict):
    sources: list[SourceOut]


class ObservationOut(_Strict):
    kind: str
    value: str


class EntityOut(_Strict):
    id: int
    canonical_title: str
    display_title: str | None
    canonical_url: str
    category: str | None
    earliest_seen: str
    source_count: int
    relevance_score: float | None
    items: list[ItemOut]
    observations: list[ObservationOut]

    def to_payload(self) -> dict:
        data = self.model_dump()
        data["items"] = [item.to_payload() for item in self.items]
        return data


class NeighbourOut(_Strict):
    entity_id: int
    title: str
    canonical_url: str
    shared_observations: list[ObservationOut]
    shared_count: int


class NeighboursPage(_Strict):
    entity_id: int
    neighbours: list[NeighbourOut]

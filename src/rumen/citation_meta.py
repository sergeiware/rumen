from __future__ import annotations

from sqlalchemy import DDL, Column, Integer, MetaData, Table, Text, event

from rumen.models import Base

VIEW_NAME = "feed_item_citation_meta"

citation_meta = Table(
    VIEW_NAME,
    MetaData(),
    Column("id", Integer),
    Column("doi", Text),
    Column("venue", Text),
)

_SQLITE = (
    f"CREATE VIEW IF NOT EXISTS {VIEW_NAME} AS "
    "SELECT id, json_extract(link_metadata, '$.identifiers.doi') AS doi, "
    "json_extract(link_metadata, '$.venue') AS venue FROM feed_items"
)
_POSTGRES = (
    f"CREATE OR REPLACE VIEW {VIEW_NAME} AS "
    "SELECT id, link_metadata -> 'identifiers' ->> 'doi' AS doi, "
    "link_metadata ->> 'venue' AS venue FROM feed_items"
)

event.listen(Base.metadata, "after_create", DDL(_SQLITE).execute_if(dialect="sqlite"))
event.listen(Base.metadata, "after_create", DDL(_POSTGRES).execute_if(dialect="postgresql"))

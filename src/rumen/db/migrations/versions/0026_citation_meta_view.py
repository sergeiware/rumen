"""View exposing only the DOI and venue of a saved item, for read-only citation access."""

from __future__ import annotations

from alembic import op

revision: str = "0026"
down_revision: str = "0024"
branch_labels = None
depends_on = None

_VIEW = "feed_item_citation_meta"
_POSTGRES_VIEW = (
    f"CREATE OR REPLACE VIEW {_VIEW} AS "
    "SELECT id, link_metadata -> 'identifiers' ->> 'doi' AS doi, "
    "link_metadata ->> 'venue' AS venue FROM feed_items"
)
_SQLITE_VIEW = (
    f"CREATE VIEW {_VIEW} AS "
    "SELECT id, json_extract(link_metadata, '$.identifiers.doi') AS doi, "
    "json_extract(link_metadata, '$.venue') AS venue FROM feed_items"
)


def upgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.execute(_POSTGRES_VIEW)
    else:
        op.execute(_SQLITE_VIEW)


def downgrade() -> None:
    op.execute(f"DROP VIEW {_VIEW}")

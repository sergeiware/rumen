"""Store revisioned graph observations.

Revision ID: 0021
Revises: 0020
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0021"
down_revision: str | None = "0020"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    from rumen.storage import backfill_graph_observations

    op.create_table(
        "graph_observations",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "pointer_id",
            sa.Integer(),
            sa.ForeignKey("feed_items.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("revision", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("value", sa.Text(), nullable=False),
        sa.Column("method", sa.Text(), nullable=False),
        sa.Column("role", sa.Text()),
        sa.Column("observed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("retracted_at", sa.DateTime(timezone=True)),
        sa.Column("retraction_reason", sa.Text()),
    )
    op.create_index(
        "idx_graph_observations_pointer",
        "graph_observations",
        ["pointer_id", "retracted_at", "kind", "value"],
    )
    op.create_index(
        "idx_graph_observations_value",
        "graph_observations",
        ["kind", "value", "retracted_at", "pointer_id"],
    )
    op.create_index(
        "idx_item_concepts_graph", "item_concepts", ["concept_id", "item_table", "facet", "item_id"]
    )
    op.create_index(
        "uq_graph_observations_active",
        "graph_observations",
        ["pointer_id", "kind", "value", "method"],
        unique=True,
        sqlite_where=sa.text("retracted_at IS NULL"),
        postgresql_where=sa.text("retracted_at IS NULL"),
    )
    backfill_graph_observations(op.get_bind())


def downgrade() -> None:
    op.drop_index("idx_item_concepts_graph", table_name="item_concepts")
    op.drop_table("graph_observations")

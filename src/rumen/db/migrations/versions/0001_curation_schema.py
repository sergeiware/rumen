"""curation schema

Revision ID: 0001
Revises:
Create Date: 2026-07-16 13:07:47.056820
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "digests",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("period_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("period_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "content_json",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=False,
        ),
        sa.Column("content_markdown", sa.Text(), nullable=False),
        sa.Column("model_used", sa.Text(), nullable=True),
        sa.Column("generated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "dropped_items",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("source_id", sa.Text(), nullable=False),
        sa.Column("url", sa.Text(), nullable=True),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("drop_reason", sa.Text(), nullable=False),
        sa.Column("drop_confidence", sa.Float(), nullable=True),
        sa.Column("dropped_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("reviewed", sa.Integer(), nullable=False),
        sa.Column("rescued", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    with op.batch_alter_table("dropped_items", schema=None) as batch_op:
        batch_op.create_index(
            "idx_dropped_items_review", ["reviewed", "drop_confidence"], unique=False
        )

    op.create_table(
        "feed_keywords",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("keyword", sa.Text(), nullable=False),
        sa.Column("keyword_type", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("keyword"),
    )
    op.create_table(
        "feed_runs",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("high_water_mark", sa.Text(), nullable=True),
        sa.Column("items_fetched", sa.Integer(), nullable=False),
        sa.Column("items_passed_filter", sa.Integer(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "feed_views",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column(
            "filter_json",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=False,
        ),
        sa.Column(
            "sort_json",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column("is_default", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("name"),
    )
    op.create_table(
        "stable_id_alias",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("from_value", sa.Text(), nullable=False),
        sa.Column("to_value", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("kind", "from_value", name="uq_stable_id_alias"),
    )
    op.create_table(
        "topic_entities",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("canonical_title", sa.Text(), nullable=False),
        sa.Column("canonical_url", sa.Text(), nullable=False),
        sa.Column("stable_id_kind", sa.Text(), nullable=True),
        sa.Column("stable_id_value", sa.Text(), nullable=True),
        sa.Column("category", sa.Text(), nullable=True),
        sa.Column("earliest_seen", sa.DateTime(timezone=True), nullable=False),
        sa.Column("source_count", sa.Integer(), nullable=False),
        sa.Column("embedding", sa.LargeBinary(), nullable=True),
        sa.Column("relevance_score", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    with op.batch_alter_table("topic_entities", schema=None) as batch_op:
        batch_op.create_index("idx_topic_entities_category", ["category"], unique=False)
        batch_op.create_index(
            "idx_topic_entities_stable_id", ["stable_id_kind", "stable_id_value"], unique=False
        )

    op.create_table(
        "digest_entities",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("digest_id", sa.Integer(), nullable=False),
        sa.Column("topic_entity_id", sa.Integer(), nullable=False),
        sa.Column("rank", sa.Integer(), nullable=True),
        sa.ForeignKeyConstraint(
            ["digest_id"],
            ["digests.id"],
        ),
        sa.ForeignKeyConstraint(
            ["topic_entity_id"],
            ["topic_entities.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("digest_id", "topic_entity_id", name="uq_digest_entities"),
    )
    with op.batch_alter_table("digest_entities", schema=None) as batch_op:
        batch_op.create_index("idx_digest_entities_digest", ["digest_id"], unique=False)

    op.create_table(
        "feed_feedback",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("topic_entity_id", sa.Integer(), nullable=False),
        sa.Column("rating", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["topic_entity_id"],
            ["topic_entities.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "feed_items",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("source_id", sa.Text(), nullable=False),
        sa.Column("url", sa.Text(), nullable=False),
        sa.Column("canonical_url", sa.Text(), nullable=True),
        sa.Column("stable_id_kind", sa.Text(), nullable=True),
        sa.Column("stable_id_value", sa.Text(), nullable=True),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("content", sa.Text(), nullable=True),
        sa.Column("author", sa.Text(), nullable=True),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ingested_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "matched_keywords",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column("category", sa.Text(), nullable=True),
        sa.Column(
            "categories",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column(
            "domains",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column("embedding", sa.LargeBinary(), nullable=True),
        sa.Column("topic_entity_id", sa.Integer(), nullable=True),
        sa.Column("match_method", sa.Text(), nullable=True),
        sa.Column("match_confidence", sa.Float(), nullable=True),
        sa.Column("classification_confidence", sa.Float(), nullable=True),
        sa.Column("classification_method", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(
            ["topic_entity_id"],
            ["topic_entities.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("source", "source_id", name="uq_feed_items_source"),
    )
    with op.batch_alter_table("feed_items", schema=None) as batch_op:
        batch_op.create_index("idx_feed_items_canonical_url", ["canonical_url"], unique=False)
        batch_op.create_index("idx_feed_items_category", ["category"], unique=False)
        batch_op.create_index("idx_feed_items_published", ["published_at"], unique=False)
        batch_op.create_index(
            "idx_feed_items_stable_id", ["stable_id_kind", "stable_id_value"], unique=False
        )
        batch_op.create_index("idx_feed_items_topic", ["topic_entity_id"], unique=False)

    op.create_table(
        "merge_candidates",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("entity_a_id", sa.Integer(), nullable=False),
        sa.Column("entity_b_id", sa.Integer(), nullable=False),
        sa.Column("similarity", sa.Float(), nullable=True),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("resolved_by", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["entity_a_id"],
            ["topic_entities.id"],
        ),
        sa.ForeignKeyConstraint(
            ["entity_b_id"],
            ["topic_entities.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("entity_a_id", "entity_b_id", name="uq_merge_candidates"),
    )
    with op.batch_alter_table("merge_candidates", schema=None) as batch_op:
        batch_op.create_index("idx_merge_candidates_status", ["status"], unique=False)

    op.create_table(
        "merge_log",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("topic_entity_id", sa.Integer(), nullable=False),
        sa.Column("feed_item_id", sa.Integer(), nullable=False),
        sa.Column("match_method", sa.Text(), nullable=False),
        sa.Column("match_confidence", sa.Float(), nullable=True),
        sa.Column("actor", sa.Text(), nullable=False),
        sa.Column("action", sa.Text(), nullable=False),
        sa.Column(
            "evidence",
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql"),
            nullable=True,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["feed_item_id"],
            ["feed_items.id"],
        ),
        sa.ForeignKeyConstraint(
            ["topic_entity_id"],
            ["topic_entities.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
    )


def downgrade() -> None:
    op.drop_table("merge_log")
    with op.batch_alter_table("merge_candidates", schema=None) as batch_op:
        batch_op.drop_index("idx_merge_candidates_status")

    op.drop_table("merge_candidates")
    with op.batch_alter_table("feed_items", schema=None) as batch_op:
        batch_op.drop_index("idx_feed_items_topic")
        batch_op.drop_index("idx_feed_items_stable_id")
        batch_op.drop_index("idx_feed_items_published")
        batch_op.drop_index("idx_feed_items_category")
        batch_op.drop_index("idx_feed_items_canonical_url")

    op.drop_table("feed_items")
    op.drop_table("feed_feedback")
    with op.batch_alter_table("digest_entities", schema=None) as batch_op:
        batch_op.drop_index("idx_digest_entities_digest")

    op.drop_table("digest_entities")
    with op.batch_alter_table("topic_entities", schema=None) as batch_op:
        batch_op.drop_index("idx_topic_entities_stable_id")
        batch_op.drop_index("idx_topic_entities_category")

    op.drop_table("topic_entities")
    op.drop_table("stable_id_alias")
    op.drop_table("feed_views")
    op.drop_table("feed_runs")
    op.drop_table("feed_keywords")
    with op.batch_alter_table("dropped_items", schema=None) as batch_op:
        batch_op.drop_index("idx_dropped_items_review")

    op.drop_table("dropped_items")
    op.drop_table("digests")

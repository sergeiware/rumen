"""Create the delivery edition table on the public migration chain."""

import sqlalchemy as sa
from alembic import op

revision: str = "0024"
down_revision: str = "0021"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "digest_editions",
        sa.Column("idempotency_key", sa.Text(), primary_key=True),
        sa.Column("period_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("period_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("subject", sa.Text(), nullable=False),
        sa.Column("html", sa.Text(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("content_sha256", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), server_default="rendered", nullable=False),
        sa.Column("attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column("error", sa.Text()),
        sa.Column("provider_message_id", sa.Text()),
        sa.Column("sent_at", sa.DateTime(timezone=True)),
        sa.UniqueConstraint("period_start", "period_end", name="uq_digest_edition_period"),
        sa.CheckConstraint(
            "status IN ('rendered', 'failed', 'sent', 'suppressed')",
            name="ck_digest_edition_status",
        ),
    )


def downgrade() -> None:
    op.drop_table("digest_editions")

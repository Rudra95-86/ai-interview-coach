"""Add smart scheduler tables

Revision ID: a1b2c3d4e5f6
Revises: 9c3d4e5f6a7b
Create Date: 2026-12-04 16:50:00.000000

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa


revision: str = "a1b2c3d4e5f6"
down_revision: Union[str, None] = "9c3d4e5f6a7b"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    tables = set(inspector.get_table_names())

    if "scheduled_sessions" not in tables:
        op.create_table(
            "scheduled_sessions",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
            sa.Column("source_interview_id", sa.Integer(), sa.ForeignKey("interviews.id", ondelete="SET NULL"), nullable=True),
            sa.Column("target_role", sa.String(length=150), nullable=False),
            sa.Column("interview_category", sa.String(length=50), nullable=False),
            sa.Column("difficulty", sa.String(length=80), nullable=False),
            sa.Column("experience_level", sa.String(length=80), nullable=False, server_default="Mid-level (3-5 years)"),
            sa.Column("duration_minutes", sa.Integer(), nullable=False, server_default="30"),
            sa.Column("focus_areas", sa.JSON(), nullable=True),
            sa.Column("rationale", sa.Text(), nullable=True),
            sa.Column("scheduled_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("timezone", sa.String(length=64), nullable=False, server_default="UTC"),
            sa.Column("status", sa.String(length=32), nullable=False, server_default="scheduled"),
            sa.Column("idempotency_key", sa.String(length=128), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
            sa.UniqueConstraint("user_id", "idempotency_key", name="uq_scheduled_sessions_user_idempotency"),
        )
        op.create_index("ix_scheduled_sessions_user_id", "scheduled_sessions", ["user_id"])
        op.create_index("ix_scheduled_sessions_scheduled_at", "scheduled_sessions", ["scheduled_at"])
        op.create_index("ix_scheduled_sessions_status", "scheduled_sessions", ["status"])

    if "scheduled_notifications" not in tables:
        op.create_table(
            "scheduled_notifications",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("session_id", sa.Integer(), sa.ForeignKey("scheduled_sessions.id", ondelete="CASCADE"), nullable=False),
            sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
            sa.Column("notification_type", sa.String(length=40), nullable=False),
            sa.Column("channel", sa.String(length=20), nullable=False),
            sa.Column("scheduled_for", sa.DateTime(timezone=True), nullable=False),
            sa.Column("status", sa.String(length=32), nullable=False, server_default="pending"),
            sa.Column("error_message", sa.Text(), nullable=True),
            sa.Column("sent_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.UniqueConstraint("session_id", "notification_type", "channel", name="uq_sched_notif_dedupe"),
        )
        op.create_index("ix_scheduled_notifications_session_id", "scheduled_notifications", ["session_id"])
        op.create_index("ix_scheduled_notifications_user_id", "scheduled_notifications", ["user_id"])
        op.create_index("ix_scheduled_notifications_scheduled_for", "scheduled_notifications", ["scheduled_for"])
        op.create_index("ix_scheduled_notifications_status", "scheduled_notifications", ["status"])


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    tables = set(inspector.get_table_names())
    if "scheduled_notifications" in tables:
        op.drop_table("scheduled_notifications")
    if "scheduled_sessions" in tables:
        op.drop_table("scheduled_sessions")


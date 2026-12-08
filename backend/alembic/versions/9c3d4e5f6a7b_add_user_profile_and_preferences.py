"""Add user full_name and preferences columns

Revision ID: 9c3d4e5f6a7b
Revises: 8b2f3c4d5e6a
Create Date: 2026-12-04 15:30:00.000000

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa


revision: str = "9c3d4e5f6a7b"
down_revision: Union[str, None] = "8b2f3c4d5e6a"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_cols = {col["name"] for col in inspector.get_columns("users")}
    if "full_name" not in existing_cols:
        op.add_column("users", sa.Column("full_name", sa.String(length=150), nullable=True))
    if "preferences" not in existing_cols:
        op.add_column("users", sa.Column("preferences", sa.JSON(), nullable=True))


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_cols = {col["name"] for col in inspector.get_columns("users")}
    if "preferences" in existing_cols:
        op.drop_column("users", "preferences")
    if "full_name" in existing_cols:
        op.drop_column("users", "full_name")


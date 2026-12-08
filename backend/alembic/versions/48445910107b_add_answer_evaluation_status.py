"""add answer evaluation status

Revision ID: 48445910107b
Revises: 5f826cfe33a0
Create Date: 2026-10-27 20:40:22.467592

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '48445910107b'
down_revision: Union[str, None] = '5f826cfe33a0'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_columns = {col["name"]: col for col in inspector.get_columns("answers")}

    if "evaluation_status" not in existing_columns:
        # 1. Add column with temporary server default 'queued' so existing rows are immediately populated
        op.add_column(
            "answers",
            sa.Column(
                "evaluation_status",
                sa.String(length=50),
                nullable=True,
                server_default=sa.text("'queued'"),
            ),
        )

        # 2. Backfill existing records: answers with feedback or analysis are marked 'completed'
        op.execute(
            sa.text(
                "UPDATE answers "
                "SET evaluation_status = 'completed' "
                "WHERE feedback IS NOT NULL OR analysis_results IS NOT NULL"
            )
        )

        # 3. Ensure all remaining answers without evaluation results are set to 'queued'
        op.execute(
            sa.text(
                "UPDATE answers "
                "SET evaluation_status = 'queued' "
                "WHERE evaluation_status IS NULL"
            )
        )

        # 4. Remove the temporary server default to align with the application model
        op.alter_column(
            "answers",
            "evaluation_status",
            server_default=None,
        )
    else:
        # If the column already exists, ensure it is nullable=True
        col_info = existing_columns["evaluation_status"]
        if not col_info.get("nullable", True):
            op.alter_column(
                "answers",
                "evaluation_status",
                nullable=True,
            )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_columns = {col["name"]: col for col in inspector.get_columns("answers")}

    if "evaluation_status" in existing_columns:
        op.drop_column("answers", "evaluation_status")

"""add role catalog

Revision ID: 7a1e2f9b8c3d
Revises: 48445910107b
Create Date: 2026-11-19 19:20:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '7a1e2f9b8c3d'
down_revision: Union[str, None] = '48445910107b'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    tables = inspector.get_table_names()

    if 'role_catalog' not in tables:
        op.create_table(
            'role_catalog',
            sa.Column('id', sa.Integer(), nullable=False),
            sa.Column('role_name', sa.String(length=120), nullable=False),
            sa.Column('normalized_name', sa.String(length=120), nullable=False),
            sa.Column('question_count', sa.Integer(), nullable=False, server_default='0'),
            sa.Column('category_summary', sa.String(length=255), nullable=False, server_default=''),
            sa.Column('aliases', sa.String(length=255), nullable=False, server_default=''),
            sa.PrimaryKeyConstraint('id'),
        )
        op.create_index(op.f('ix_role_catalog_id'), 'role_catalog', ['id'], unique=False)
        op.create_index(op.f('ix_role_catalog_role_name'), 'role_catalog', ['role_name'], unique=True)
        op.create_index(op.f('ix_role_catalog_normalized_name'), 'role_catalog', ['normalized_name'], unique=True)


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    tables = inspector.get_table_names()

    if 'role_catalog' in tables:
        op.drop_index(op.f('ix_role_catalog_normalized_name'), table_name='role_catalog')
        op.drop_index(op.f('ix_role_catalog_role_name'), table_name='role_catalog')
        op.drop_index(op.f('ix_role_catalog_id'), table_name='role_catalog')
        op.drop_table('role_catalog')


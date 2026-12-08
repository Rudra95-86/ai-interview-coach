"""add candidate dataset and annotations

Revision ID: 8b2f3c4d5e6a
Revises: 7a1e2f9b8c3d
Create Date: 2026-11-20 15:20:00.000000

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '8b2f3c4d5e6a'
down_revision: Union[str, None] = '7a1e2f9b8c3d'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    tables = inspector.get_table_names()
    from sqlalchemy.dialects import postgresql
    participant_type = sa.String(length=36).with_variant(postgresql.UUID(as_uuid=True), "postgresql")

    if 'dataset_participants' not in tables:
        op.create_table(
            'dataset_participants',
            sa.Column('participant_id', participant_type, nullable=False),
            sa.Column('name', sa.String(length=255), nullable=False),
            sa.Column('email', sa.String(length=255), nullable=True),
            sa.Column('consent_form_version', sa.String(length=50), nullable=True, server_default='v1.0'),
            sa.Column('consent_date', sa.DateTime(), nullable=True),
            sa.PrimaryKeyConstraint('participant_id'),
        )
        op.create_index(op.f('ix_dataset_participants_email'), 'dataset_participants', ['email'], unique=True)

    if 'candidate_answers' not in tables:
        op.create_table(
            'candidate_answers',
            sa.Column('id', sa.Integer(), nullable=False),
            sa.Column('answer_uid', sa.String(length=64), nullable=False),
            sa.Column('participant_id', participant_type, nullable=True),
            sa.Column('question_id', sa.String(length=64), nullable=True),
            sa.Column('question_text', sa.Text(), nullable=False),
            sa.Column('target_role', sa.String(length=120), nullable=False),
            sa.Column('experience_level', sa.String(length=30), nullable=False),
            sa.Column('interview_category', sa.String(length=50), nullable=False),
            sa.Column('difficulty', sa.String(length=30), nullable=True, server_default='medium'),
            sa.Column('transcript', sa.Text(), nullable=False),
            sa.Column('duration_seconds', sa.Float(), nullable=True, server_default='0.0'),
            sa.Column('audio_path', sa.String(length=500), nullable=True),
            sa.Column('video_path', sa.String(length=500), nullable=True),
            sa.Column('source', sa.String(length=100), nullable=True, server_default='pilot_interview_session'),
            sa.Column('consent_version', sa.String(length=50), nullable=True, server_default='v1.0'),
            sa.Column('consent_date', sa.DateTime(), nullable=True),
            sa.Column('created_at', sa.DateTime(), nullable=True),
            sa.Column('status', sa.String(length=30), nullable=True, server_default='pending_annotation'),
            sa.ForeignKeyConstraint(['participant_id'], ['dataset_participants.participant_id']),
            sa.PrimaryKeyConstraint('id'),
        )
        op.create_index(op.f('ix_candidate_answers_id'), 'candidate_answers', ['id'], unique=False)
        op.create_index(op.f('ix_candidate_answers_answer_uid'), 'candidate_answers', ['answer_uid'], unique=True)
        op.create_index(op.f('ix_candidate_answers_participant_id'), 'candidate_answers', ['participant_id'], unique=False)
        op.create_index(op.f('ix_candidate_answers_question_id'), 'candidate_answers', ['question_id'], unique=False)
        op.create_index(op.f('ix_candidate_answers_target_role'), 'candidate_answers', ['target_role'], unique=False)
        op.create_index(op.f('ix_candidate_answers_experience_level'), 'candidate_answers', ['experience_level'], unique=False)
        op.create_index(op.f('ix_candidate_answers_interview_category'), 'candidate_answers', ['interview_category'], unique=False)

    if 'answer_annotations' not in tables:
        op.create_table(
            'answer_annotations',
            sa.Column('id', sa.Integer(), nullable=False),
            sa.Column('annotation_uid', sa.String(length=64), nullable=False),
            sa.Column('answer_id', sa.Integer(), nullable=False),
            sa.Column('annotator_id', sa.String(length=100), nullable=False),
            sa.Column('rubric_version', sa.String(length=50), nullable=True, server_default='interview-rubrics-v2'),
            sa.Column('relevance_score', sa.Float(), nullable=False),
            sa.Column('substance_score', sa.Float(), nullable=False),
            sa.Column('supporting_detail_score', sa.Float(), nullable=False),
            sa.Column('clarity_score', sa.Float(), nullable=False),
            sa.Column('overall_score', sa.Float(), nullable=False),
            sa.Column('justification', sa.Text(), nullable=True),
            sa.Column('status', sa.String(length=30), nullable=True, server_default='submitted'),
            sa.Column('unsuitable_reason', sa.String(length=100), nullable=True),
            sa.Column('is_adjudicated', sa.Boolean(), nullable=True, server_default='0'),
            sa.Column('adjudicator_id', sa.String(length=100), nullable=True),
            sa.Column('adjudication_notes', sa.Text(), nullable=True),
            sa.Column('created_at', sa.DateTime(), nullable=True),
            sa.Column('updated_at', sa.DateTime(), nullable=True),
            sa.ForeignKeyConstraint(['answer_id'], ['candidate_answers.id'], ondelete='CASCADE'),
            sa.PrimaryKeyConstraint('id'),
        )
        op.create_index(op.f('ix_answer_annotations_id'), 'answer_annotations', ['id'], unique=False)
        op.create_index(op.f('ix_answer_annotations_annotation_uid'), 'answer_annotations', ['annotation_uid'], unique=True)
        op.create_index(op.f('ix_answer_annotations_answer_id'), 'answer_annotations', ['answer_id'], unique=False)
        op.create_index(op.f('ix_answer_annotations_annotator_id'), 'answer_annotations', ['annotator_id'], unique=False)

    if 'annotation_audit_logs' not in tables:
        op.create_table(
            'annotation_audit_logs',
            sa.Column('id', sa.Integer(), nullable=False),
            sa.Column('annotation_id', sa.Integer(), nullable=False),
            sa.Column('annotator_id', sa.String(length=100), nullable=False),
            sa.Column('action', sa.String(length=50), nullable=False),
            sa.Column('previous_scores', sa.Text(), nullable=True),
            sa.Column('new_scores', sa.Text(), nullable=True),
            sa.Column('revision_reason', sa.Text(), nullable=False),
            sa.Column('timestamp', sa.DateTime(), nullable=True),
            sa.ForeignKeyConstraint(['annotation_id'], ['answer_annotations.id'], ondelete='CASCADE'),
            sa.PrimaryKeyConstraint('id'),
        )
        op.create_index(op.f('ix_annotation_audit_logs_id'), 'annotation_audit_logs', ['id'], unique=False)
        op.create_index(op.f('ix_annotation_audit_logs_annotation_id'), 'annotation_audit_logs', ['annotation_id'], unique=False)


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    tables = inspector.get_table_names()

    if 'annotation_audit_logs' in tables:
        op.drop_table('annotation_audit_logs')
    if 'answer_annotations' in tables:
        op.drop_table('answer_annotations')
    if 'candidate_answers' in tables:
        op.drop_table('candidate_answers')
    if 'dataset_participants' in tables:
        op.drop_table('dataset_participants')

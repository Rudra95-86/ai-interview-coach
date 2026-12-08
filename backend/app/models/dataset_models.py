import datetime
import uuid
from sqlalchemy import Column, Integer, String, Float, ForeignKey, DateTime, Boolean, Text
from sqlalchemy.orm import relationship
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from app.db.database import Base


# Helper for cross-dialect UUID / string compatibility (Postgres UUID, SQLite String)
GUID = String(36).with_variant(PG_UUID(as_uuid=True), "postgresql")


# --- 1. PII Registry (Strictly isolated from ML pipelines) ---
class Participant(Base):
    __tablename__ = "dataset_participants"

    # participant_id is the ONLY pseudonymous link between PII and ML data
    participant_id = Column(GUID, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String(255), nullable=False)           # PII
    email = Column(String(255), unique=True, index=True) # PII
    consent_form_version = Column(String(50), default="v1.0")
    consent_date = Column(DateTime, default=datetime.datetime.utcnow)

    answers = relationship("DatasetAnswer", back_populates="participant")
    candidate_answers = relationship("CandidateAnswer", back_populates="participant")


# --- 2. Anonymized Candidate Answers (Role-Aware ML Data) ---
class CandidateAnswer(Base):
    __tablename__ = "candidate_answers"

    id = Column(Integer, primary_key=True, index=True)
    answer_uid = Column(String(64), unique=True, index=True, default=lambda: f"ans_{uuid.uuid4().hex[:12]}")
    participant_id = Column(GUID, ForeignKey("dataset_participants.participant_id"), index=True)

    question_id = Column(String(64), index=True)
    question_text = Column(Text, nullable=False)
    target_role = Column(String(120), nullable=False, index=True)
    experience_level = Column(String(30), nullable=False, index=True) # entry, mid, senior
    interview_category = Column(String(50), nullable=False, index=True) # Technical, Behavioral, Scenario-based
    difficulty = Column(String(30), default="medium")

    transcript = Column(Text, nullable=False)
    duration_seconds = Column(Float, default=0.0)
    audio_path = Column(String(500), nullable=True)
    video_path = Column(String(500), nullable=True)

    source = Column(String(100), default="pilot_interview_session")
    consent_version = Column(String(50), default="v1.0")
    consent_date = Column(DateTime, default=datetime.datetime.utcnow)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    status = Column(String(30), default="pending_annotation") # pending_annotation, partially_annotated, fully_annotated, flagged_unsuitable, adjudicated

    participant = relationship("Participant", back_populates="candidate_answers")
    annotations = relationship("AnswerAnnotation", back_populates="answer", cascade="all, delete-orphan")


# --- 3. Human Annotations on Standardized 4-Dimension Rubric ---
class AnswerAnnotation(Base):
    __tablename__ = "answer_annotations"

    id = Column(Integer, primary_key=True, index=True)
    annotation_uid = Column(String(64), unique=True, index=True, default=lambda: f"ann_{uuid.uuid4().hex[:12]}")
    answer_id = Column(Integer, ForeignKey("candidate_answers.id"), index=True)
    annotator_id = Column(String(100), nullable=False, index=True) # Pseudonymous
    rubric_version = Column(String(50), default="interview-rubrics-v2")

    # 4 Rubric Dimensions (0.0 to 5.0 scale)
    relevance_score = Column(Float, nullable=False)         # 25%
    substance_score = Column(Float, nullable=False)         # 35%
    supporting_detail_score = Column(Float, nullable=False) # 25%
    clarity_score = Column(Float, nullable=False)           # 15%

    # Overall score = 0.35 * substance + 0.25 * relevance + 0.25 * supporting_detail + 0.15 * clarity
    overall_score = Column(Float, nullable=False)

    justification = Column(Text, nullable=True)
    status = Column(String(30), default="submitted") # draft, submitted, flagged_unsuitable, adjudicated
    unsuitable_reason = Column(String(100), nullable=True) # unintelligible, blank_response, off_topic, corrupted_audio, other

    is_adjudicated = Column(Boolean, default=False)
    adjudicator_id = Column(String(100), nullable=True)
    adjudication_notes = Column(Text, nullable=True)

    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)

    answer = relationship("CandidateAnswer", back_populates="annotations")
    audit_logs = relationship("AnnotationAuditLog", back_populates="annotation", cascade="all, delete-orphan")


# --- 4. Annotation Revision & Audit Log ---
class AnnotationAuditLog(Base):
    __tablename__ = "annotation_audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    annotation_id = Column(Integer, ForeignKey("answer_annotations.id"), index=True)
    annotator_id = Column(String(100), nullable=False)
    action = Column(String(50), nullable=False) # create, update, flag, adjudicate

    previous_scores = Column(Text, nullable=True) # JSON representation
    new_scores = Column(Text, nullable=True)      # JSON representation
    revision_reason = Column(Text, nullable=False)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

    annotation = relationship("AnswerAnnotation", back_populates="audit_logs")


# --- 5. Backward-Compatible Legacy Dataset Models ---
class DatasetAnswer(Base):
    __tablename__ = "dataset_answers"

    id = Column(Integer, primary_key=True, index=True)
    participant_id = Column(GUID, ForeignKey("dataset_participants.participant_id"))

    question = Column(String(500), nullable=False)
    video_path = Column(String(500))
    audio_path = Column(String(500))
    transcript = Column(Text)
    duration_seconds = Column(Float)

    participant = relationship("Participant", back_populates="answers")
    ratings = relationship("HumanRating", back_populates="answer")


class HumanRating(Base):
    __tablename__ = "dataset_ratings"

    id = Column(Integer, primary_key=True, index=True)
    answer_id = Column(Integer, ForeignKey("dataset_answers.id"))
    evaluator_id = Column(String(100), nullable=False)

    communication = Column(Integer, nullable=False)
    clarity = Column(Integer, nullable=False)
    answer_quality = Column(Integer, nullable=False)
    technical_quality = Column(Integer, nullable=False)
    structure = Column(Integer, nullable=False)
    delivery = Column(Integer, nullable=False)
    overall = Column(Integer, nullable=False)

    answer = relationship("DatasetAnswer", back_populates="ratings")

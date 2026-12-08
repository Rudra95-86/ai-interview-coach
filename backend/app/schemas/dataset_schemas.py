from pydantic import BaseModel, Field, EmailStr, ConfigDict, field_validator
from uuid import UUID
from typing import Optional, List, Dict, Any, Union
from datetime import datetime


# --- Participant Schemas ---
class ParticipantCreate(BaseModel):
    name: str = Field(..., min_length=1)
    email: EmailStr
    consent_form_version: str = Field(default="v1.0")


class ParticipantResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    participant_id: str
    name: str
    email: str
    consent_form_version: str
    consent_date: Optional[datetime] = None

    @field_validator("participant_id", mode="before")
    @classmethod
    def coerce_participant_id(cls, v: Any) -> str:
        return str(v) if v is not None else ""


# --- Candidate Answer Schemas ---
class CandidateAnswerCreate(BaseModel):
    participant_id: Union[str, UUID]
    question_id: Optional[str] = None
    question_text: str = Field(..., min_length=5)
    target_role: str = Field(..., min_length=2)
    experience_level: str = Field(default="mid") # entry, mid, senior
    interview_category: str = Field(default="Technical") # Technical, Behavioral, Scenario-based
    difficulty: str = Field(default="medium")
    transcript: str = Field(..., min_length=1)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    audio_path: Optional[str] = None
    video_path: Optional[str] = None
    source: str = Field(default="pilot_interview_session")
    consent_version: str = Field(default="v1.0")

    @field_validator("participant_id", mode="before")
    @classmethod
    def coerce_participant_id(cls, v: Any) -> str:
        return str(v) if v is not None else ""


class CandidateAnswerResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    answer_uid: str
    participant_id: str
    question_id: Optional[str]
    question_text: str
    target_role: str
    experience_level: str
    interview_category: str
    difficulty: str
    transcript: str
    duration_seconds: float
    source: str
    status: str
    created_at: Optional[datetime] = None
    annotation_count: int = 0
    annotations: List[Dict[str, Any]] = []

    @field_validator("participant_id", mode="before")
    @classmethod
    def coerce_participant_id(cls, v: Any) -> str:
        return str(v) if v is not None else ""


# --- Human Annotation Schemas ---
class AnswerAnnotationCreate(BaseModel):
    annotator_id: str = Field(..., min_length=2)
    relevance_score: float = Field(..., ge=0.0, le=5.0)
    substance_score: float = Field(..., ge=0.0, le=5.0)
    supporting_detail_score: float = Field(..., ge=0.0, le=5.0)
    clarity_score: float = Field(..., ge=0.0, le=5.0)
    justification: Optional[str] = None
    status: str = Field(default="submitted")
    unsuitable_reason: Optional[str] = None


class AnswerAnnotationUpdate(BaseModel):
    relevance_score: Optional[float] = Field(default=None, ge=0.0, le=5.0)
    substance_score: Optional[float] = Field(default=None, ge=0.0, le=5.0)
    supporting_detail_score: Optional[float] = Field(default=None, ge=0.0, le=5.0)
    clarity_score: Optional[float] = Field(default=None, ge=0.0, le=5.0)
    justification: Optional[str] = None
    revision_reason: str = Field(..., min_length=5, description="Audited explanation for the score change")
    status: Optional[str] = None
    unsuitable_reason: Optional[str] = None


class AnswerAnnotationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    annotation_uid: str
    answer_id: int
    annotator_id: str
    rubric_version: str
    relevance_score: float
    substance_score: float
    supporting_detail_score: float
    clarity_score: float
    overall_score: float
    justification: Optional[str] = None
    status: str
    unsuitable_reason: Optional[str] = None
    is_adjudicated: bool
    adjudicator_id: Optional[str] = None
    adjudication_notes: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class AnnotationAuditLogResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    annotation_id: int
    annotator_id: str
    action: str
    previous_scores: Optional[Dict[str, Any]] = None
    new_scores: Optional[Dict[str, Any]] = None
    revision_reason: str
    timestamp: Optional[datetime] = None


class AnnotationAdjudicationCreate(BaseModel):
    adjudicator_id: str = Field(..., min_length=2)
    relevance_score: float = Field(..., ge=0.0, le=5.0)
    substance_score: float = Field(..., ge=0.0, le=5.0)
    supporting_detail_score: float = Field(..., ge=0.0, le=5.0)
    clarity_score: float = Field(..., ge=0.0, le=5.0)
    adjudication_notes: str = Field(..., min_length=5)


class FlagUnsuitableCreate(BaseModel):
    annotator_id: str = Field(..., min_length=2)
    unsuitable_reason: str = Field(..., min_length=3) # unintelligible, blank_response, off_topic, corrupted_audio, other
    justification: str = Field(..., min_length=5)


class DatasetExportRequest(BaseModel):
    version: str = Field(default="v1.0")


# --- Legacy Phase 15 Schemas (Preserved for 100% backward compatibility) ---
class DatasetAnswerCreate(BaseModel):
    participant_id: UUID
    question: str
    video_path: Optional[str] = None
    audio_path: Optional[str] = None
    transcript: str
    duration_seconds: float


class HumanRatingCreate(BaseModel):
    evaluator_id: str
    communication: int = Field(ge=1, le=5)
    clarity: int = Field(ge=1, le=5)
    answer_quality: int = Field(ge=1, le=5)
    technical_quality: int = Field(ge=1, le=5)
    structure: int = Field(ge=1, le=5)
    delivery: int = Field(ge=1, le=5)
    overall: int = Field(ge=1, le=5)

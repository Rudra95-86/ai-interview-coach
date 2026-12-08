from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ScoreBreakdown(BaseModel):
    model_config = ConfigDict(extra="ignore")

    relevance: float = Field(ge=0, le=5)
    substance: float = Field(ge=0, le=5)
    supporting_detail: float = Field(ge=0, le=5)
    clarity: float = Field(ge=0, le=5)


class AccuracyAssessment(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: Literal[
        "verified", "inconsistent", "unverifiable", "not_applicable", "unavailable",
        "consistent", "issues_found", "uncertain", "not_assessed"
    ]
    explanation: str = ""
    claims_to_verify: list[str] = Field(default_factory=list)


class EvidenceItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    criterion: str
    status: Literal["directly_observed", "inferred", "unavailable"]
    excerpt: str | None = None
    finding: str
    why_it_matters: str
    confidence: Literal["low", "medium", "high"] = "low"
    limitation: str = ""


class AnswerFeedbackModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    what_worked: list[str] = Field(default_factory=list)
    what_to_improve: list[str] = Field(default_factory=list)
    suggestion: str | None = None
    score_breakdown: ScoreBreakdown | None = None
    evidence: list[EvidenceItem] = Field(default_factory=list)
    accuracy_assessment: AccuracyAssessment | None = None
    assessment_summary: str | None = None
    practice_task: str | None = None
    retry_goal: str | None = None
    answer_outline: list[str] = Field(default_factory=list)
    missing_concepts: list[str] = Field(default_factory=list)
    improved_example: dict[str, Any] | None = None


class GeminiEvaluationModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    overall_score: float | None = None
    answer_scores: list[float | None] = Field(default_factory=list)
    sub_scores: dict[str, Any] = Field(default_factory=dict)
    strengths: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    limitations: list[str] | str = Field(default_factory=list)
    answer_feedback: list[AnswerFeedbackModel] = Field(default_factory=list)
    confidence_analysis: dict[str, Any] = Field(default_factory=dict)

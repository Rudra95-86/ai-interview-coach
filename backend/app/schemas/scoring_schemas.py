from pydantic import BaseModel
from typing import List, Dict, Any

class SubScore(BaseModel):
    category: str
    value: float
    explanation: str
    contributing_signals: List[str]

class ScoringResult(BaseModel):
    overall: float
    confidence: str
    prediction_uncertainty: Dict[str, Any] | None = None
    validation_status: str | None = None
    is_heuristic_imitation: bool | None = None
    sub_scores: List[SubScore]
    # Hardcoded guardrail to prevent false AI claims
    limitations: str = "Scores reflect observable behavioral/textual signals only and do not measure true human emotion, intent, or absolute confidence."

class ScoreRequest(BaseModel):
    features: Dict[str, Any]
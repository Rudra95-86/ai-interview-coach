from pydantic import BaseModel
from typing import List, Dict, Optional

class TrendPoint(BaseModel):
    interview_id: str
    timestamp: str  # ISO format date
    overall: float
    communication: float
    technical: float
    structure: float
    speech: float
    visual: float

class TrendSummary(BaseModel):
    metric: str
    baseline_value: float
    latest_value: float
    delta: float
    trend_direction: str  # "Up", "Down", "Flat"
    message: str

class ProgressResponse(BaseModel):
    history: List[TrendPoint]
    summaries: List[TrendSummary]

class ProgressRequest(BaseModel):
    # Expecting chronological list of interview scores
    interviews: List[TrendPoint]
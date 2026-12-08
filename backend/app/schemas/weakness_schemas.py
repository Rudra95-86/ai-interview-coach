from pydantic import BaseModel
from typing import List, Dict, Any

class WeaknessItem(BaseModel):
    issue_name: str
    description: str
    frequency: int
    classification: str  # "Recurring" or "One-Time"

class WeaknessMapResponse(BaseModel):
    total_answers_analyzed: int
    recurring_issues: List[WeaknessItem]
    one_time_issues: List[WeaknessItem]

class WeaknessMapRequest(BaseModel):
    historical_features: List[Dict[str, Any]]
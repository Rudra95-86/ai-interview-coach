from pydantic import BaseModel
from typing import List, Dict, Any

class FeedbackItem(BaseModel):
    category: str
    observation: str
    evidence: str
    recommendation: str

class FeedbackResponse(BaseModel):
    strengths: List[FeedbackItem]
    weaknesses: List[FeedbackItem]

class FeedbackRequest(BaseModel):
    features: Dict[str, Any]
from pydantic import BaseModel
from typing import Dict, List

class QuestionMix(BaseModel):
    behavioral: float
    technical: float
    situational: float
    resume_based: float

class ModeConfig(BaseModel):
    mode_id: str
    title: str
    description: str
    difficulty_baseline: int  # 1 to 5
    stress_mode_enabled: bool
    question_mix: QuestionMix
    focus_skills: List[str]  # e.g., ["Python", "System Design"] for technical modes

class ModeListResponse(BaseModel):
    modes: List[ModeConfig]
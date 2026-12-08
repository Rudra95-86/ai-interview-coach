from pydantic import BaseModel, Field
from typing import List

class PracticeTask(BaseModel):
    weakness: str
    exercise: str
    target_metric: str
    questions_to_attempt: int
    is_completed: bool = False

class PracticeDay(BaseModel):
    day_number: int
    focus_area: str
    tasks: List[PracticeTask]

class PracticePlanResponse(BaseModel):
    duration_days: int
    schedule: List[PracticeDay]

class PracticePlanRequest(BaseModel):
    duration_days: int = Field(default=7, ge=7, le=30)
    recurring_weaknesses: List[str]
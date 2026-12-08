from fastapi import APIRouter
from app.schemas.practice_schemas import PracticePlanResponse, PracticePlanRequest
from app.services.practice_engine import PracticeEngine

router = APIRouter()
practice_engine = PracticeEngine()

@router.post("/generate", response_model=PracticePlanResponse)
def generate_practice_plan(request: PracticePlanRequest):
    """
    Generates a personalized daily practice schedule based on the candidate's 
    most pressing recurring weaknesses.
    """
    return practice_engine.generate_plan(
        duration_days=request.duration_days, 
        weaknesses=request.recurring_weaknesses
    )
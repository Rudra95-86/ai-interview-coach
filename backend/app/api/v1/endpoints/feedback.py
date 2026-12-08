from fastapi import APIRouter
from app.schemas.feedback_schemas import FeedbackResponse, FeedbackRequest
from app.services.feedback_engine import FeedbackEngine

router = APIRouter()
feedback_engine = FeedbackEngine()

@router.post("/", response_model=FeedbackResponse)
def generate_actionable_feedback(request: FeedbackRequest):
    """
    Generates specific, evidence-based strengths and weaknesses based on raw interview features.
    """
    return feedback_engine.generate_feedback(request.features)
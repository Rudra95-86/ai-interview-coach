from fastapi import APIRouter
from app.schemas.improvement_schemas import ImprovementResponse, ImprovementRequest
from app.services.improvement_engine import ImprovementEngine

router = APIRouter()
improvement_engine = ImprovementEngine()

@router.post("/compare", response_model=ImprovementResponse)
def compare_retry_attempt(request: ImprovementRequest):
    """
    Compares the multimodal features of an original answer against a retried answer 
    to calculate specific performance improvements.
    """
    return improvement_engine.compare_answers(request.original_features, request.retry_features)
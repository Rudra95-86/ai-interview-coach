from fastapi import APIRouter
from app.schemas.progress_schemas import ProgressResponse, ProgressRequest
from app.services.progress_engine import ProgressEngine

router = APIRouter()
progress_engine = ProgressEngine()

@router.post("/trends", response_model=ProgressResponse)
def get_candidate_progress(request: ProgressRequest):
    """
    Takes a chronological history of a candidate's interviews and calculates 
    their personal baseline and ongoing performance trends.
    """
    return progress_engine.calculate_progress(request.interviews)
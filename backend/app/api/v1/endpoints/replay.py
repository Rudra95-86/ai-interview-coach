from fastapi import APIRouter
from app.schemas.replay_schemas import ReplayDataResponse, ReplayRequest
from app.services.replay_engine import ReplayEngine

router = APIRouter()
replay_engine = ReplayEngine()

@router.post("/timeline", response_model=ReplayDataResponse)
def generate_replay_timeline(request: ReplayRequest):
    """
    Aggregates raw timestamped ML data into a synchronized timeline 
    for the frontend video player.
    """
    return replay_engine.generate_timeline(
        answer_id=request.answer_id,
        transcript_words=request.transcript_words,
        cv_frames=request.cv_frames
    )
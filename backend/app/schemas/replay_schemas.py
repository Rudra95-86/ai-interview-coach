from pydantic import BaseModel
from typing import List, Dict, Any

class TimelineEvent(BaseModel):
    timestamp_sec: float
    event_type: str  # "filler_word", "long_pause", "eye_contact_drop", "fast_speech"
    description: str
    severity: str    # "low", "medium", "high"

class ReplayDataResponse(BaseModel):
    answer_id: str
    video_url: str
    events: List[TimelineEvent]

class ReplayRequest(BaseModel):
    answer_id: str
    # Simulating the raw arrays that Whisper and MediaPipe would save to the DB
    transcript_words: List[Dict[str, Any]]
    cv_frames: List[Dict[str, Any]]
from typing import List, Dict, Any
from app.schemas.replay_schemas import ReplayDataResponse, TimelineEvent

class ReplayEngine:
    def __init__(self):
        self.filler_words = {"um", "uh", "like", "basically", "you know"}

    def generate_timeline(self, answer_id: str, transcript_words: List[Dict[str, Any]], cv_frames: List[Dict[str, Any]]) -> ReplayDataResponse:
        events = []
        
        # 1. Analyze Transcript for Filler Words and Pauses
        previous_end = 0.0
        for idx, word_data in enumerate(transcript_words):
            word = word_data.get("word", "").lower().strip(".,!?")
            t_start = word_data.get("start", 0.0)
            t_end = word_data.get("end", 0.0)
            
            # Detect Filler Words
            if word in self.filler_words:
                events.append(TimelineEvent(
                    timestamp_sec=t_start,
                    event_type="filler_word",
                    description=f"Used filler word '{word}'",
                    severity="low"
                ))
            
            # Detect Long Pauses (Gap between previous word and current word)
            if idx > 0:
                pause_duration = t_start - previous_end
                if pause_duration > 3.0:  # Pause longer than 3 seconds
                    events.append(TimelineEvent(
                        timestamp_sec=previous_end,
                        event_type="long_pause",
                        description=f"Long pause ({round(pause_duration, 1)}s)",
                        severity="medium"
                    ))
            
            previous_end = t_end

        # 2. Analyze CV Frames for Eye Contact Drops
        for frame in cv_frames:
            # If eye contact drops below 50% for this specific timestamp
            if frame.get("eye_contact_ratio", 1.0) < 0.5:
                events.append(TimelineEvent(
                    timestamp_sec=frame.get("timestamp_sec", 0.0),
                    event_type="eye_contact_drop",
                    description="Looked away from camera",
                    severity="medium"
                ))

        # 3. Sort chronologically so the frontend timeline renders left-to-right correctly
        events.sort(key=lambda x: x.timestamp_sec)

        return ReplayDataResponse(
            answer_id=answer_id,
            video_url=f"/media/answers/{answer_id}.mp4",  # Placeholder for actual S3/local URL
            events=events
        )
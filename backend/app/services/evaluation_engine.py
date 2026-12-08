import os
import re
import json
import time
import requests
from collections import Counter
from dotenv import load_dotenv
from sqlalchemy.orm import Session
from app.models.interview import Answer
from app.services.vision_engine import analyze_video_vision

load_dotenv()

# --- 1. TRANSCRIPTION (Deepgram) ---
def transcribe_audio(file_path: str, content_type: str = "audio/webm") -> dict:
    api_key = os.getenv("DEEPGRAM_API_KEY")

    if not api_key:
        return {
            "status": "unavailable",
            "transcript": None,
            "message": "Server transcription is not configured.",
        }

    try:
        url = "https://api.deepgram.com/v1/listen?model=nova-2&smart_format=true"
        headers = {
            "Authorization": f"Token {api_key}",
            "Content-Type": content_type,
        }
        with open(file_path, "rb") as audio_file:
            for attempt in range(2):
                audio_file.seek(0)
                try:
                    response = requests.post(
                        url,
                        headers=headers,
                        data=audio_file,
                        timeout=(10, 45),
                    )
                    if response.status_code in {408, 429, 500, 502, 503, 504} and attempt == 0:
                        time.sleep(0.5)
                        continue
                    response.raise_for_status()
                    break
                except requests.RequestException as error:
                    status_code = getattr(
                        getattr(error, "response", None), "status_code", None
                    )
                    retryable = (
                        isinstance(error, (requests.Timeout, requests.ConnectionError))
                        or status_code in {408, 429, 500, 502, 503, 504}
                    )
                    if attempt == 0 and retryable:
                        time.sleep(0.5)
                        continue
                    raise
        data = response.json()
        transcript = (
            data.get("results", {})
            .get("channels", [{}])[0]
            .get("alternatives", [{}])[0]
            .get("transcript", "")
        )
        if not isinstance(transcript, str) or not transcript.strip():
            return {
                "status": "empty",
                "transcript": None,
                "message": "No speech was detected in the recording.",
            }
        return {"status": "transcribed", "transcript": transcript.strip(), "message": None}
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as error:
        status_code = getattr(getattr(error, "response", None), "status_code", None)
        print(f"Deepgram transcription failed (HTTP {status_code or 'unavailable'}).")
        return {
            "status": "failed",
            "transcript": None,
            "message": (
                f"Speech-to-text provider returned HTTP {status_code}."
                if isinstance(status_code, int)
                else "Speech-to-text provider request failed."
            ),
        }


# --- 2. PHASE 12: NLP METRICS & STAR ANALYSIS ---
def calculate_text_heuristics(transcript: str):
    words = re.findall(r'\b\w+\b', transcript.lower())
    word_count = len(words)
    
    if word_count == 0:
        return {"answer_length": 0, "vocabulary_richness": 0, "repetition": []}
    
    unique_words = set(words)
    vocab_richness = round(len(unique_words) / word_count, 2)
    
    stop_words = {"the", "and", "a", "to", "of", "in", "i", "is", "that", "it", "on", "you", "this", "for", "my", "so", "um", "uh"}
    meaningful_words = [w for w in words if w not in stop_words]
    counts = Counter(meaningful_words)
    repetitions = [word for word, count in counts.items() if count >= 4]
    
    return {
        "answer_length": word_count,
        "vocabulary_richness": vocab_richness,
        "repetition": repetitions
    }

def analyze_answer_nlp(question: str, transcript: str):
    heuristics = calculate_text_heuristics(transcript)
    
    if heuristics["answer_length"] < 5:
        return {
            **heuristics,
            "relevance": "N/A - Answer too short",
            "semantic_similarity": "Low",
            "answer_completeness": "Incomplete",
            "clarity": "Answer too brief to evaluate",
            "technical_depth": "Low",
            "keyword_concept_coverage": [],
            "is_behavioral": False,
            "star_detection": None
        }

    prompt = f"""
    Analyze the candidate's answer to the question provided.
    
    Question: "{question}"
    Transcript: "{transcript}"
    """
    
    # Define the exact JSON schema we require
    schema = {
        "type": "object",
        "properties": {
            "relevance": {"type": "string"},
            "semantic_similarity": {"type": "string"},
            "answer_completeness": {"type": "string"},
            "clarity": {"type": "string"},
            "technical_depth": {"type": "string"},
            "keyword_concept_coverage": {
                "type": "array",
                "items": {"type": "string"}
            },
            "is_behavioral": {"type": "boolean"},
            "star_detection": {
                "type": "object",
                "properties": {
                    "situation": {"type": ["string", "null"]},
                    "task": {"type": ["string", "null"]},
                    "action": {"type": ["string", "null"]},
                    "result": {"type": ["string", "null"]},
                    "missing_components": {
                        "type": "array",
                        "items": {"type": "string"}
                    }
                }
            }
        },
        "required": ["relevance", "semantic_similarity", "answer_completeness", "clarity", "technical_depth", "keyword_concept_coverage", "is_behavioral", "star_detection"]
    }
    
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": "gemma3:4b",
        "prompt": prompt,
        "stream": False,
        "format": schema # Pass the schema directly to the format parameter
    }
    
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        
        # Because we used a strict schema, the response is guaranteed to be valid JSON with correct keys
        llm_analysis = json.loads(response.json()['response'])
        return {**heuristics, **llm_analysis}
        
    except Exception as e:
        print(f"DEBUG: NLP Analysis failed: {e}")
        return heuristics

# --- 3. BACKGROUND TASK PIPELINE ---
def process_interview_answer(answer_id: int, file_path: str, question_text: str, db: Session):
    # Step A: Speech to Text (Deepgram)
    transcription = transcribe_audio(file_path)
    transcript = transcription.get("transcript") or ""
    
    # Step B: Phase 12 NLP Analysis (Gemma)
    nlp_results = analyze_answer_nlp(question_text, transcript)
    
    # Step C: Phase 13 Computer Vision Analysis (MediaPipe)
    vision_results = analyze_video_vision(file_path)
    
    # Format the feedback text 
    feedback_text = (
        f"Relevance: {nlp_results.get('relevance')}\n\n"
        f"Completeness: {nlp_results.get('answer_completeness')}\n\n"
        f"Clarity: {nlp_results.get('clarity')}\n\n"
        f"Technical Depth: {nlp_results.get('technical_depth')}\n\n"
        f"Length: {nlp_results.get('answer_length')} words | Vocabulary Richness: {nlp_results.get('vocabulary_richness')}\n\n"
        f"---\n"
        f"Visual Behavior:\n"
        f"- Face Visibility: {vision_results.get('face_visibility_pct', 0)}%\n"
        f"- Forward Gaze/Orientation: {vision_results.get('forward_orientation_pct', 0)}%\n"
        f"*Note: {vision_results.get('disclaimer', '')}*"
    )
    
    if nlp_results.get("is_behavioral") and nlp_results.get("star_detection"):
        star = nlp_results["star_detection"]
        missing = ", ".join(star.get("missing_components", [])) or "None"
        feedback_text += (
            f"\n\nSTAR Analysis:\n"
            f"- Situation: {star.get('situation')}\n"
            f"- Task: {star.get('task')}\n"
            f"- Action: {star.get('action')}\n"
            f"- Result: {star.get('result')}\n"
            f"- Missing: {missing}"
        )

    # Step D: Save to Database
    answer = db.query(Answer).filter(Answer.id == answer_id).first()
    if answer:
        answer.transcript = transcript
        answer.feedback = {
            "legacy_feedback": feedback_text,
            "transcription": {
                "status": transcription["status"],
                "message": transcription["message"],
            },
        }
        db.commit()
        print(f"DEBUG: Successfully processed NLP and Vision for Answer ID {answer_id}")
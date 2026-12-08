from typing import Dict, Any
from app.schemas.feedback_schemas import FeedbackResponse, FeedbackItem

class FeedbackEngine:
    def generate_feedback(self, features: Dict[str, Any]) -> FeedbackResponse:
        strengths = []
        weaknesses = []

        # 1. Answer Structure (STAR framework)
        if features.get('nlp_star_presence', 0) == 1:
            strengths.append(FeedbackItem(
                category="Structure",
                observation="Excellent behavioral framework.",
                evidence="Detected clear components of Situation, Task, Action, and Result.",
                recommendation="Continue using the STAR method for all experience-based questions."
            ))
        else:
            weaknesses.append(FeedbackItem(
                category="Structure",
                observation="Incomplete behavioral structure.",
                evidence="The answer was missing a clear, measurable Result or Outcome.",
                recommendation="Explicitly state the measurable outcome or business impact at the end of your answer."
            ))

        # 2. Technical Depth & Relevance
        tech_depth = features.get('nlp_technical_depth', 0)
        if tech_depth > 0.7:
            strengths.append(FeedbackItem(
                category="Technical",
                observation="Strong technical context.",
                evidence=f"High density of role-specific concepts (Score: {tech_depth:.2f}).",
                recommendation="Maintain this level of detail to prove hands-on experience."
            ))
        elif tech_depth < 0.4:
            weaknesses.append(FeedbackItem(
                category="Technical",
                observation="Lacking technical specifics.",
                evidence="The response used generic terminology instead of specific tools, frameworks, or metrics.",
                recommendation="Incorporate the exact technologies or methodologies you used to solve the problem."
            ))

        # 3. Speech Dynamics (Pacing & Pauses)
        pause_ratio = features.get('speech_pause_ratio', 0)
        wpm = features.get('speech_speaking_rate_wpm', 130)
        
        if pause_ratio > 0.25:
            weaknesses.append(FeedbackItem(
                category="Delivery",
                observation="Excessive dead air.",
                evidence=f"Silence accounted for {pause_ratio * 100:.0f}% of the audio duration.",
                recommendation="It's okay to take 2-3 seconds to think before speaking, but avoid long mid-sentence pauses. Use transition phrases if you need to gather your thoughts."
            ))
        elif wpm > 160:
            weaknesses.append(FeedbackItem(
                category="Delivery",
                observation="Speaking too rapidly.",
                evidence=f"Pace was {wpm:.0f} words per minute (optimal is 130-150).",
                recommendation="Take a deliberate breath between sentences to naturally regulate your pacing and allow the interviewer to absorb the information."
            ))

        # 4. Observable Visual Behaviors (Eye Contact/Gaze)
        eye_contact = features.get('cv_eye_contact_ratio', 1.0)
        if eye_contact < 0.6:
            weaknesses.append(FeedbackItem(
                category="Visual Signals",
                observation="Low camera engagement.",
                evidence=f"Gaze was directed away from the camera for {(1.0 - eye_contact) * 100:.0f}% of the answer.",
                recommendation="Look directly at the camera lens, not the screen, to simulate direct eye contact with the interviewer."
            ))

        # Ensure we always return at least something if a perfectly average profile is submitted
        if not strengths:
            strengths.append(FeedbackItem(
                category="General", observation="Baseline met.", evidence="Metrics were within standard ranges.", recommendation="Keep practicing to push metrics into the 'excellent' tier."
            ))

        return FeedbackResponse(strengths=strengths, weaknesses=weaknesses)
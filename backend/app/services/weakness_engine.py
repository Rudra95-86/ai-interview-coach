from typing import List, Dict, Any
from app.schemas.weakness_schemas import WeaknessMapResponse, WeaknessItem

class WeaknessEngine:
    def __init__(self):
        # Define thresholds that constitute a "failure" for a specific metric
        self.issue_definitions = {
            "weak_technical_depth": {
                "desc": "Consistently providing shallow technical context.",
                "check": lambda f: f.get("nlp_technical_depth", 1.0) < 0.5
            },
            "poor_star_structure": {
                "desc": "Failing to frame behavioral answers with a clear Situation, Task, Action, and Result.",
                "check": lambda f: f.get("nlp_star_presence", 1) == 0
            },
            "fast_speaking": {
                "desc": "Speaking too rapidly (over 160 WPM), making it hard for interviewers to follow.",
                "check": lambda f: f.get("speech_speaking_rate_wpm", 140) > 160
            },
            "high_dead_air": {
                "desc": "Leaving excessive long pauses or silence during the response.",
                "check": lambda f: f.get("speech_pause_ratio", 0) > 0.25
            },
            "low_eye_contact": {
                "desc": "Looking away from the camera/interviewer too frequently.",
                "check": lambda f: f.get("cv_eye_contact_ratio", 1.0) < 0.6
            }
        }

    def generate_weakness_map(self, historical_features: List[Dict[str, Any]]) -> WeaknessMapResponse:
        total_answers = len(historical_features)
        issue_counts = {key: 0 for key in self.issue_definitions.keys()}
        
        # Tally up violations across all historical answers
        for features in historical_features:
            for issue_key, rule in self.issue_definitions.items():
                if rule["check"](features):
                    issue_counts[issue_key] += 1
                    
        recurring = []
        one_time = []
        
        for issue_key, count in issue_counts.items():
            if count == 0:
                continue
                
            item = WeaknessItem(
                issue_name=issue_key.replace("_", " ").title(),
                description=self.issue_definitions[issue_key]["desc"],
                frequency=count,
                classification="Recurring" if count > 1 else "One-Time"
            )
            
            # If it happened more than once, it's a habit.
            if count > 1:
                recurring.append(item)
            else:
                one_time.append(item)
                
        # Sort recurring issues by frequency (highest first)
        recurring.sort(key=lambda x: x.frequency, reverse=True)

        return WeaknessMapResponse(
            total_answers_analyzed=total_answers,
            recurring_issues=recurring,
            one_time_issues=one_time
        )
from typing import List
from app.schemas.practice_schemas import PracticePlanResponse, PracticeDay, PracticeTask

class PracticeEngine:
    def __init__(self):
        # Remediation mapping for known weaknesses
        self.exercise_library = {
            "Poor Star Structure": {
                "exercise": "Answer behavioral questions using the STAR method. Write down the 'Result' metric before answering to ensure you don't forget it.",
                "target_metric": "STAR Presence = 1 (100%)",
                "questions": 3
            },
            "Weak Technical Depth": {
                "exercise": "Answer role-specific questions. Focus on naming the exact frameworks, libraries, or algorithms you used.",
                "target_metric": "Technical Depth Score > 0.7",
                "questions": 3
            },
            "Fast Speaking": {
                "exercise": "Practice pacing. Take a deliberate 1-second pause after every sentence.",
                "target_metric": "Speaking Rate < 150 WPM",
                "questions": 2
            },
            "High Dead Air": {
                "exercise": "Practice fluid transitions. When you need to think, use transition phrases ('That's a great question, in my experience...') instead of dead silence.",
                "target_metric": "Pause Ratio < 0.2",
                "questions": 2
            },
            "Low Eye Contact": {
                "exercise": "Place a sticky note next to your webcam. Speak directly to the sticky note, treating it as the interviewer's eyes.",
                "target_metric": "Eye Contact Ratio > 0.8",
                "questions": 2
            }
        }

    def generate_plan(self, duration_days: int, weaknesses: List[str]) -> PracticePlanResponse:
        schedule = []
        
        # If no weaknesses are provided, give a general maintenance plan
        active_weaknesses = weaknesses if weaknesses else ["Poor Star Structure", "High Dead Air"]
        
        # Distribute weaknesses across the requested days
        for day in range(1, duration_days + 1):
            # Rotate through the weaknesses so the user focuses on one primary issue per day
            focus_weakness = active_weaknesses[(day - 1) % len(active_weaknesses)]
            remedy = self.exercise_library.get(focus_weakness, {
                "exercise": f"General practice focusing on {focus_weakness}.",
                "target_metric": "Improve overall score",
                "questions": 2
            })
            
            task = PracticeTask(
                weakness=focus_weakness,
                exercise=remedy["exercise"],
                target_metric=remedy["target_metric"],
                questions_to_attempt=remedy["questions"],
                is_completed=False
            )
            
            schedule.append(PracticeDay(
                day_number=day,
                focus_area=focus_weakness,
                tasks=[task]
            ))
            
        return PracticePlanResponse(
            duration_days=duration_days,
            schedule=schedule
        )
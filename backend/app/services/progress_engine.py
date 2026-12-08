from typing import List
from app.schemas.progress_schemas import ProgressResponse, TrendPoint, TrendSummary

class ProgressEngine:
    def __init__(self):
        # The metrics we want to track over time
        self.tracking_metrics = [
            {"key": "overall", "label": "Overall Performance"},
            {"key": "communication", "label": "Communication Skills"},
            {"key": "technical", "label": "Technical Depth"},
            {"key": "structure", "label": "Answer Structure"},
            {"key": "speech", "label": "Speech Dynamics"},
            {"key": "visual", "label": "Visual Signals"}
        ]

    def calculate_progress(self, chronological_interviews: List[TrendPoint]) -> ProgressResponse:
        if not chronological_interviews:
            return ProgressResponse(history=[], summaries=[])

        # Baseline is considered the first interview
        baseline = chronological_interviews[0]
        # Latest is the last interview in the array
        latest = chronological_interviews[-1]

        summaries = []

        # We only generate summaries if there is more than 1 interview to compare
        if len(chronological_interviews) > 1:
            for metric in self.tracking_metrics:
                k = metric["key"]
                label = metric["label"]
                
                base_val = getattr(baseline, k)
                latest_val = getattr(latest, k)
                delta = round(latest_val - base_val, 1)

                if delta > 0:
                    direction = "Up"
                    msg = f"Your {label} has improved by {delta} points since your baseline."
                elif delta < 0:
                    direction = "Down"
                    msg = f"Your {label} has dropped by {abs(delta)} points compared to your baseline."
                else:
                    direction = "Flat"
                    msg = f"Your {label} has remained consistent with your baseline."

                summaries.append(TrendSummary(
                    metric=label,
                    baseline_value=base_val,
                    latest_value=latest_val,
                    delta=delta,
                    trend_direction=direction,
                    message=msg
                ))

        return ProgressResponse(
            history=chronological_interviews,
            summaries=summaries
        )
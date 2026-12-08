from typing import Dict, Any
from app.schemas.improvement_schemas import ImprovementResponse, MetricDelta

class ImprovementEngine:
    def __init__(self):
        # Define which metrics we want to compare for the user
        self.target_metrics = [
            "nlp_technical_depth",
            "nlp_clarity_score",
            "cv_eye_contact_ratio",
            "speech_pause_ratio",
            "speech_speaking_rate_wpm",
            "nlp_star_presence"
        ]
        
        # Define metrics where a LOWER value is actually an improvement
        self.lower_is_better = {
            "speech_pause_ratio": True
        }

    def compare_answers(self, original: Dict[str, Any], retry: Dict[str, Any]) -> ImprovementResponse:
        deltas = []
        improvements_count = 0
        
        for metric in self.target_metrics:
            orig_val = original.get(metric, 0.0)
            retry_val = retry.get(metric, 0.0)
            
            # Calculate raw delta
            delta = round(retry_val - orig_val, 3)
            
            # Determine if this was an actual improvement
            if self.lower_is_better.get(metric, False):
                is_improvement = delta < 0
            else:
                # For WPM, we consider moving closer to the ideal 140 WPM as an improvement
                if metric == "speech_speaking_rate_wpm":
                    orig_diff = abs(140.0 - orig_val)
                    retry_diff = abs(140.0 - retry_val)
                    is_improvement = retry_diff < orig_diff
                else:
                    is_improvement = delta > 0
                    
            if is_improvement:
                improvements_count += 1
                
            deltas.append(MetricDelta(
                metric_name=metric,
                original_value=round(orig_val, 3),
                retry_value=round(retry_val, 3),
                delta=delta,
                is_improvement=is_improvement
            ))
            
        # Generate dynamic summary
        total = len(self.target_metrics)
        if improvements_count >= (total / 2):
            summary = f"Great job! You improved in {improvements_count} out of {total} key areas on your second attempt."
        elif improvements_count > 0:
            summary = f"You made progress in {improvements_count} area(s), but try to focus on maintaining your other metrics as well."
        else:
            summary = "Your metrics dropped slightly on this attempt. Take a breath and review the feedback before trying again."

        return ImprovementResponse(
            metrics=deltas,
            summary=summary
        )
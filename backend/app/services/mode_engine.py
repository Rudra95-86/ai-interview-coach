from typing import List, Optional
from app.schemas.mode_schemas import ModeConfig, QuestionMix

class ModeEngine:
    def __init__(self):
        # Configurable architecture: New modes are just dictionary entries, not new code.
        self.available_modes = {
            "hr_standard": ModeConfig(
                mode_id="hr_standard",
                title="HR & Behavioral Interview",
                description="Focuses on culture fit, past experiences, and soft skills using the STAR method.",
                difficulty_baseline=2,
                stress_mode_enabled=False,
                question_mix=QuestionMix(behavioral=0.6, technical=0.0, situational=0.2, resume_based=0.2),
                focus_skills=["Communication", "Leadership", "Conflict Resolution"]
            ),
            "tech_standard": ModeConfig(
                mode_id="tech_standard",
                title="Technical Interview",
                description="Deep dive into problem-solving, specific technologies, and system architecture.",
                difficulty_baseline=3,
                stress_mode_enabled=False,
                question_mix=QuestionMix(behavioral=0.1, technical=0.7, situational=0.1, resume_based=0.1),
                focus_skills=["Role-specific Tech Stack", "Problem Solving"]
            ),
            "stress_test": ModeConfig(
                mode_id="stress_test",
                title="Stress Interview",
                description="High pressure, rapid-fire follow-ups, and highly critical follow-up questions.",
                difficulty_baseline=4,
                stress_mode_enabled=True,
                question_mix=QuestionMix(behavioral=0.3, technical=0.3, situational=0.4, resume_based=0.0),
                focus_skills=["Grace under pressure", "Critical Thinking"]
            ),
            "campus_placement": ModeConfig(
                mode_id="campus_placement",
                title="Campus Placement (Fresher)",
                description="Designed for recent graduates. Focuses heavily on academic projects and potential.",
                difficulty_baseline=1,
                stress_mode_enabled=False,
                question_mix=QuestionMix(behavioral=0.4, technical=0.3, situational=0.1, resume_based=0.2),
                focus_skills=["Academic Projects", "Core Fundamentals", "Learnability"]
            )
        }

    def get_all_modes(self) -> List[ModeConfig]:
        """Returns all available interview modes."""
        return list(self.available_modes.values())

    def get_mode(self, mode_id: str) -> Optional[ModeConfig]:
        """Returns a specific mode configuration."""
        return self.available_modes.get(mode_id)
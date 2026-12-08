from pydantic import BaseModel
from typing import List, Dict, Any

class SystemStats(BaseModel):
    total_users: int
    total_interviews: int
    average_overall_score: float

class ModelPerformance(BaseModel):
    model_name: str
    mae: float
    rmse: float
    top_features: List[Dict[str, Any]]

class ResearchDashboardResponse(BaseModel):
    system_stats: SystemStats
    common_weaknesses: List[Dict[str, Any]]
    model_performance: ModelPerformance
from pydantic import BaseModel
from typing import Dict, Any, List

class MetricDelta(BaseModel):
    metric_name: str
    original_value: float
    retry_value: float
    delta: float
    is_improvement: bool

class ImprovementResponse(BaseModel):
    metrics: List[MetricDelta]
    summary: str

class ImprovementRequest(BaseModel):
    original_features: Dict[str, Any]
    retry_features: Dict[str, Any]
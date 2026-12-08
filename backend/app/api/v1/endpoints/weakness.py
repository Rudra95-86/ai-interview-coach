from fastapi import APIRouter
from app.schemas.weakness_schemas import WeaknessMapResponse, WeaknessMapRequest
from app.services.weakness_engine import WeaknessEngine

router = APIRouter()
weakness_engine = WeaknessEngine()

@router.post("/map", response_model=WeaknessMapResponse)
def generate_personal_weakness_map(request: WeaknessMapRequest):
    """
    Analyzes historical answer features to identify recurring habits vs. isolated mistakes.
    """
    return weakness_engine.generate_weakness_map(request.historical_features)
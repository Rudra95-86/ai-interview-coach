from fastapi import APIRouter, HTTPException
from app.schemas.mode_schemas import ModeListResponse, ModeConfig
from app.services.mode_engine import ModeEngine

router = APIRouter()
mode_engine = ModeEngine()

@router.get("/", response_model=ModeListResponse)
def list_available_modes():
    """
    Retrieves all available specialized interview modes.
    """
    return {"modes": mode_engine.get_all_modes()}

@router.get("/{mode_id}", response_model=ModeConfig)
def get_specific_mode(mode_id: str):
    """
    Retrieves the configuration for a specific interview mode.
    """
    mode = mode_engine.get_mode(mode_id)
    if not mode:
        raise HTTPException(status_code=404, detail="Interview mode not found.")
    return mode
from fastapi import APIRouter
from app.schemas.admin_schemas import ResearchDashboardResponse
from app.services.admin_engine import AdminEngine

router = APIRouter()
admin_engine = AdminEngine()

@router.get("/dashboard", response_model=ResearchDashboardResponse)
def get_research_dashboard():
    """
    Retrieves anonymized, aggregated system statistics and ML model 
    performance metrics for research and administration purposes.
    """
    return admin_engine.get_dashboard_data()
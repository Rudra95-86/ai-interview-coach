from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from pydantic import BaseModel
from app.api import deps
from app.models.user import User
from app.models.document import JobDescription
from app.services.job_parser import parse_job_description

router = APIRouter()

class JobCreate(BaseModel):
    title: str
    description_text: str

@router.post("/")
def create_job_description(
    job_in: JobCreate,
    db: Session = Depends(deps.get_db),
    current_user: User = Depends(deps.get_current_user)
):
    try:
        parsed_data = parse_job_description(job_in.description_text)
        
        db_job = JobDescription(
            user_id=current_user.id,
            title=job_in.title,
            parsed_data=parsed_data
        )
        db.add(db_job)
        db.commit()
        db.refresh(db_job)
        
        return {"id": db_job.id, "title": db_job.title, "parsed_data": parsed_data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
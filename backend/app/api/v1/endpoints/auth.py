from datetime import timedelta, datetime, timezone
from typing import Any, Dict
from fastapi import APIRouter, Depends, HTTPException, Response, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified
from app.api import deps
from app.models.user import User
from app.models.interview import Interview, Answer
from app.models.document import Resume, JobDescription
from app.schemas.user import (
    AccountDeleteRequest,
    PasswordChangeRequest,
    UserCreate,
    UserPreferencesUpdate,
    UserProfileUpdate,
    UserResponse,
)
from app.schemas.token import Token
from app.services import user_service
from app.core.security import get_password_hash, verify_password, create_access_token
from app.core.config import settings
from app.api.v1.endpoints.interviews import _collect_answer_recording_files


router = APIRouter()


@router.post("/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def register(user_in: UserCreate, db: Session = Depends(deps.get_db)):
    user = user_service.get_user_by_email(db, email=user_in.email)
    if user:
        raise HTTPException(
            status_code=400,
            detail="The user with this email already exists in the system."
        )
    return user_service.create_user(db, user_in)


@router.post("/login", response_model=Token)
def login_access_token(db: Session = Depends(deps.get_db), form_data: OAuth2PasswordRequestForm = Depends()):
    user = user_service.get_user_by_email(db, email=form_data.username)
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(status_code=400, detail="Incorrect email or password")
    elif not user.is_active:
        raise HTTPException(status_code=400, detail="Inactive user")

    access_token_expires = timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(user.id, expires_delta=access_token_expires)
    return {"access_token": access_token, "token_type": "bearer"}


@router.get("/me", response_model=UserResponse)
def read_current_user(current_user: UserResponse = Depends(deps.get_current_user)):
    if isinstance(current_user, UserResponse):
        return current_user
    return UserResponse.model_validate(current_user, from_attributes=True)


@router.patch("/profile", response_model=UserResponse)
def update_profile(
    profile_in: UserProfileUpdate,
    db: Session = Depends(deps.get_db),
    current_user: UserResponse = Depends(deps.get_current_user),
):
    user_orm = db.query(User).filter(User.id == current_user.id).first()
    if user_orm is None:
        raise HTTPException(status_code=404, detail="User not found.")
    user_orm.full_name = profile_in.full_name
    db.commit()
    db.refresh(user_orm)
    return UserResponse.model_validate(user_orm, from_attributes=True)


@router.post("/change-password", response_model=Dict[str, str])
def change_password(
    payload: PasswordChangeRequest,
    db: Session = Depends(deps.get_db),
    current_user: UserResponse = Depends(deps.get_current_user),
):
    user_orm = db.query(User).filter(User.id == current_user.id).first()
    if user_orm is None:
        raise HTTPException(status_code=404, detail="User not found.")
    if not verify_password(payload.current_password, user_orm.hashed_password):
        raise HTTPException(status_code=400, detail="Current password is incorrect.")
    if payload.current_password == payload.new_password:
        raise HTTPException(status_code=400, detail="New password must differ from your current password.")
    user_orm.hashed_password = get_password_hash(payload.new_password)
    db.commit()
    return {"message": "Password updated successfully."}


@router.patch("/preferences", response_model=UserResponse)
def update_preferences(
    prefs_in: UserPreferencesUpdate,
    db: Session = Depends(deps.get_db),
    current_user: UserResponse = Depends(deps.get_current_user),
):
    user_orm = db.query(User).filter(User.id == current_user.id).first()
    if user_orm is None:
        raise HTTPException(status_code=404, detail="User not found.")

    merged = dict(user_orm.preferences) if isinstance(user_orm.preferences, dict) else {}
    updates = prefs_in.model_dump(exclude_unset=True)
    if "notifications" in updates and isinstance(updates["notifications"], dict):
        existing_notifs = dict(merged.get("notifications") or {})
        existing_notifs.update(updates["notifications"])
        updates["notifications"] = existing_notifs
    if "availability" in updates and isinstance(updates["availability"], dict):
        existing_avail = dict(merged.get("availability") or {})
        existing_avail.update(updates["availability"])
        updates["availability"] = existing_avail

    merged.update(updates)
    user_orm.preferences = merged
    flag_modified(user_orm, "preferences")
    db.commit()
    db.refresh(user_orm)
    return UserResponse.model_validate(user_orm, from_attributes=True)


@router.get("/export-data", response_model=Dict[str, Any])
def export_user_data(
    db: Session = Depends(deps.get_db),
    current_user: UserResponse = Depends(deps.get_current_user),
):
    user_orm = db.query(User).filter(User.id == current_user.id).first()
    if user_orm is None:
        raise HTTPException(status_code=404, detail="User not found.")

    interviews = (
        db.query(Interview)
        .filter(Interview.user_id == current_user.id)
        .order_by(Interview.created_at.desc())
        .all()
    )
    exported_interviews = []
    for interview in interviews:
        answers = (
            db.query(Answer)
            .filter(Answer.interview_id == interview.id)
            .order_by(Answer.id.asc())
            .all()
        )
        exported_interviews.append(
            {
                "interview_id": interview.id,
                "status": interview.status,
                "overall_score": interview.overall_score,
                "created_at": interview.created_at.isoformat() if interview.created_at else None,
                "answers": [
                    {
                        "answer_id": ans.id,
                        "question_text": ans.question_text,
                        "transcript": ans.transcript,
                        "evaluation_status": ans.evaluation_status,
                        "has_video_recording": bool(ans.video_path),
                        "has_audio_recording": bool(ans.audio_path),
                        "analysis_results": ans.analysis_results,
                    }
                    for ans in answers
                ],
            }
        )

    return {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "account": {
            "id": user_orm.id,
            "email": user_orm.email,
            "full_name": user_orm.full_name,
            "role": "Administrator" if user_orm.is_admin else "Candidate",
            "created_at": user_orm.created_at.isoformat() if user_orm.created_at else None,
            "preferences": user_orm.preferences or {},
        },
        "interviews": exported_interviews,
    }


@router.delete("/account", status_code=204)
def delete_account(
    payload: AccountDeleteRequest,
    db: Session = Depends(deps.get_db),
    current_user: UserResponse = Depends(deps.get_current_user),
):
    user_orm = db.query(User).filter(User.id == current_user.id).first()
    if user_orm is None:
        raise HTTPException(status_code=404, detail="User not found.")
    if not verify_password(payload.password, user_orm.hashed_password):
        raise HTTPException(status_code=400, detail="Password confirmation is incorrect.")

    interviews = db.query(Interview).filter(Interview.user_id == current_user.id).all()
    recording_files = set()
    for interview in interviews:
        answers = db.query(Answer).filter(Answer.interview_id == interview.id).all()
        recording_files.update(_collect_answer_recording_files(interview.id, answers))
        for answer in answers:
            db.delete(answer)
        db.delete(interview)

    db.query(Resume).filter(Resume.user_id == current_user.id).delete()
    db.query(JobDescription).filter(JobDescription.user_id == current_user.id).delete()
    db.delete(user_orm)
    db.commit()

    for recording_file in recording_files:
        if recording_file.is_file():
            recording_file.unlink()

    return Response(status_code=204)

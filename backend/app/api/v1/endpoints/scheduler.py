from datetime import datetime, timedelta, timezone
import hmac
import os
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo
from fastapi import APIRouter, Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from app.api import deps
from app.models.interview import Interview
from app.models.scheduler import ScheduledNotification, ScheduledSession
from app.models.user import User
from app.schemas.scheduler_schemas import (
    ScheduleApproveRequest,
    ScheduleRescheduleRequest,
    normalize_to_utc,
)
from app.schemas.user import UserResponse
from app.services.email_service import (
    build_session_email_content,
    is_smtp_configured,
    send_session_email,
)
from app.services.reminder_worker import process_due_reminders_batch
from app.services.scheduler_service import generate_next_practice_recommendation

router = APIRouter()


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _serialize_session(session: ScheduledSession) -> Dict[str, Any]:
    return {
        "id": session.id,
        "source_interview_id": session.source_interview_id,
        "target_role": session.target_role,
        "interview_category": session.interview_category,
        "difficulty": session.difficulty,
        "experience_level": session.experience_level,
        "duration_minutes": session.duration_minutes,
        "focus_areas": session.focus_areas or [],
        "rationale": session.rationale,
        "scheduled_at": session.scheduled_at.isoformat() if session.scheduled_at else None,
        "timezone": session.timezone,
        "status": session.status,
        "created_at": session.created_at.isoformat() if session.created_at else None,
        "notifications": [
            {
                "id": n.id,
                "notification_type": n.notification_type,
                "channel": n.channel,
                "scheduled_for": n.scheduled_for.isoformat() if n.scheduled_for else None,
                "status": n.status,
                "error_message": n.error_message,
                "sent_at": n.sent_at.isoformat() if n.sent_at else None,
            }
            for n in (session.notifications or [])
        ],
    }


def _upsert_notification(
    db: Session,
    *,
    session_id: int,
    user_id: int,
    notification_type: str,
    channel: str,
    scheduled_for: datetime,
    status_val: str,
    error_message: Optional[str] = None,
    sent_at: Optional[datetime] = None,
) -> ScheduledNotification:
    existing = (
        db.query(ScheduledNotification)
        .filter(
            ScheduledNotification.session_id == session_id,
            ScheduledNotification.notification_type == notification_type,
            ScheduledNotification.channel == channel,
        )
        .first()
    )
    if existing:
        existing.scheduled_for = scheduled_for
        existing.status = status_val
        existing.error_message = error_message
        existing.sent_at = sent_at
        return existing

    notif = ScheduledNotification(
        session_id=session_id,
        user_id=user_id,
        notification_type=notification_type,
        channel=channel,
        scheduled_for=scheduled_for,
        status=status_val,
        error_message=error_message,
        sent_at=sent_at,
    )
    db.add(notif)
    return notif


def _schedule_and_send_notifications(
    db: Session,
    *,
    session: ScheduledSession,
    user: User,
    now_utc: datetime,
) -> None:
    prefs = user.preferences if isinstance(user.preferences, dict) else {}
    avail = prefs.get("availability") if isinstance(prefs.get("availability"), dict) else {}
    notif_prefs = prefs.get("notifications") if isinstance(prefs.get("notifications"), dict) else {}

    want_24h = avail.get("reminder_24h", True)
    want_1h = avail.get("reminder_1h", True)
    want_email = bool(avail.get("email_reminders", True) or notif_prefs.get("email_notifications", False))

    tz = ZoneInfo(session.timezone or "UTC")
    scheduled_utc = _ensure_utc(session.scheduled_at)
    formatted_time = scheduled_utc.astimezone(tz).strftime("%b %d, %Y at %I:%M %p")

    # 1. Immediate in-app confirmation
    _upsert_notification(
        db,
        session_id=session.id,
        user_id=user.id,
        notification_type="approval_confirmation",
        channel="in_app",
        scheduled_for=now_utc,
        status_val="sent",
        sent_at=now_utc,
    )

    # 2. Immediate confirmation email (if enabled)
    if want_email:
        subj, body = build_session_email_content(
            event_kind="approval_confirmation",
            target_role=session.target_role,
            category=session.interview_category,
            difficulty=session.difficulty,
            duration_minutes=session.duration_minutes,
            formatted_time=formatted_time,
            timezone_name=session.timezone,
            focus_areas=session.focus_areas or [],
            session_id=session.id,
        )
        res = send_session_email(to_email=user.email, subject=subj, body_text=body)
        _upsert_notification(
            db,
            session_id=session.id,
            user_id=user.id,
            notification_type="approval_confirmation",
            channel="email",
            scheduled_for=now_utc,
            status_val=res.status,
            error_message=res.detail,
            sent_at=now_utc if res.status == "sent" else None,
        )

    # 3. Future 24h & 1h reminders
    for notif_type, delta, enabled in (
        ("reminder_24h", timedelta(hours=24), want_24h),
        ("reminder_1h", timedelta(hours=1), want_1h),
    ):
        send_at = scheduled_utc - delta
        if not enabled or send_at <= now_utc:
            continue
        _upsert_notification(
            db,
            session_id=session.id,
            user_id=user.id,
            notification_type=notif_type,
            channel="in_app",
            scheduled_for=send_at,
            status_val="pending",
        )
        if want_email:
            _upsert_notification(
                db,
                session_id=session.id,
                user_id=user.id,
                notification_type=notif_type,
                channel="email",
                scheduled_for=send_at,
                status_val="pending",
            )


@router.get("/recommendation/{interview_id}", response_model=Dict[str, Any])
def get_recommendation_for_interview(
    interview_id: int,
    db: Session = Depends(deps.get_db),
    current_user: UserResponse = Depends(deps.get_current_user),
):
    interview = (
        db.query(Interview)
        .filter(Interview.id == interview_id, Interview.user_id == current_user.id)
        .first()
    )
    if interview is None:
        raise HTTPException(status_code=404, detail="Interview not found.")

    user_orm = db.query(User).filter(User.id == current_user.id).first()
    if user_orm is None:
        raise HTTPException(status_code=404, detail="User not found.")

    recommendation = generate_next_practice_recommendation(db, user_orm, interview)
    existing_session = (
        db.query(ScheduledSession)
        .filter(
            ScheduledSession.user_id == current_user.id,
            ScheduledSession.source_interview_id == interview_id,
            ScheduledSession.status == "scheduled",
        )
        .first()
    )
    recommendation["already_scheduled_session"] = (
        _serialize_session(existing_session) if existing_session else None
    )
    recommendation["smtp_configured"] = is_smtp_configured()
    return recommendation


@router.get("/sessions", response_model=Dict[str, Any])
def list_scheduled_sessions(
    db: Session = Depends(deps.get_db),
    current_user: UserResponse = Depends(deps.get_current_user),
):
    sessions = (
        db.query(ScheduledSession)
        .filter(ScheduledSession.user_id == current_user.id)
        .order_by(ScheduledSession.scheduled_at.asc())
        .all()
    )
    now_utc = datetime.now(timezone.utc)
    upcoming = [s for s in sessions if s.status == "scheduled"]
    completed = [s for s in sessions if s.status == "completed"]
    cancelled = [s for s in sessions if s.status == "cancelled"]

    next_session = next(
        (s for s in upcoming if _ensure_utc(s.scheduled_at) >= now_utc - timedelta(minutes=15)),
        upcoming[0] if upcoming else None,
    )

    # Also compute latest recommendation if user has at least one completed interview and no upcoming session
    latest_recommendation = None
    if not upcoming:
        latest_interview = (
            db.query(Interview)
            .filter(Interview.user_id == current_user.id)
            .order_by(Interview.created_at.desc())
            .first()
        )
        if latest_interview:
            user_orm = db.query(User).filter(User.id == current_user.id).first()
            if user_orm:
                latest_recommendation = generate_next_practice_recommendation(db, user_orm, latest_interview)

    return {
        "upcoming": [_serialize_session(s) for s in upcoming],
        "completed": [_serialize_session(s) for s in reversed(completed)],
        "cancelled": [_serialize_session(s) for s in reversed(cancelled)],
        "next_session": _serialize_session(next_session) if next_session else None,
        "recommended_next": latest_recommendation,
        "smtp_configured": is_smtp_configured(),
    }


@router.post("/sessions", response_model=Dict[str, Any], status_code=status.HTTP_201_CREATED)
def approve_and_create_session(
    payload: ScheduleApproveRequest,
    db: Session = Depends(deps.get_db),
    current_user: UserResponse = Depends(deps.get_current_user),
):
    user_orm = db.query(User).filter(User.id == current_user.id).first()
    if user_orm is None:
        raise HTTPException(status_code=404, detail="User not found.")

    if payload.source_interview_id is not None:
        src = (
            db.query(Interview)
            .filter(
                Interview.id == payload.source_interview_id,
                Interview.user_id == current_user.id,
            )
            .first()
        )
        if src is None:
            raise HTTPException(status_code=404, detail="Source interview not found.")

    if payload.idempotency_key:
        existing_idem = (
            db.query(ScheduledSession)
            .filter(
                ScheduledSession.user_id == current_user.id,
                ScheduledSession.idempotency_key == payload.idempotency_key,
            )
            .first()
        )
        if existing_idem:
            return _serialize_session(existing_idem)

    scheduled_utc = normalize_to_utc(payload.scheduled_at, payload.timezone)
    now_utc = datetime.now(timezone.utc)
    if scheduled_utc <= now_utc:
        raise HTTPException(status_code=400, detail="Scheduled date and time must be in the future.")

    duplicate_slot = (
        db.query(ScheduledSession)
        .filter(
            ScheduledSession.user_id == current_user.id,
            ScheduledSession.status == "scheduled",
            ScheduledSession.scheduled_at == scheduled_utc,
        )
        .first()
    )
    if duplicate_slot:
        raise HTTPException(
            status_code=409,
            detail="You already have a practice session scheduled at that date and time.",
        )

    session = ScheduledSession(
        user_id=current_user.id,
        source_interview_id=payload.source_interview_id,
        target_role=payload.target_role.strip(),
        interview_category=payload.interview_category,
        difficulty=payload.difficulty,
        experience_level=payload.experience_level,
        duration_minutes=payload.duration_minutes,
        focus_areas=payload.focus_areas,
        rationale=payload.rationale,
        scheduled_at=scheduled_utc,
        timezone=payload.timezone,
        status="scheduled",
        idempotency_key=payload.idempotency_key,
    )
    db.add(session)
    db.flush()

    _schedule_and_send_notifications(db, session=session, user=user_orm, now_utc=now_utc)
    db.commit()
    db.refresh(session)
    return _serialize_session(session)


@router.patch("/sessions/{session_id}/reschedule", response_model=Dict[str, Any])
def reschedule_session(
    session_id: int,
    payload: ScheduleRescheduleRequest,
    db: Session = Depends(deps.get_db),
    current_user: UserResponse = Depends(deps.get_current_user),
):
    session = (
        db.query(ScheduledSession)
        .filter(ScheduledSession.id == session_id, ScheduledSession.user_id == current_user.id)
        .first()
    )
    if session is None:
        raise HTTPException(status_code=404, detail="Scheduled session not found.")
    if session.status != "scheduled":
        raise HTTPException(status_code=400, detail="Only upcoming scheduled sessions can be rescheduled.")

    target_tz = payload.timezone or session.timezone
    new_utc = normalize_to_utc(payload.scheduled_at, target_tz)
    now_utc = datetime.now(timezone.utc)
    if new_utc <= now_utc:
        raise HTTPException(status_code=400, detail="New scheduled time must be in the future.")

    conflict = (
        db.query(ScheduledSession)
        .filter(
            ScheduledSession.user_id == current_user.id,
            ScheduledSession.id != session.id,
            ScheduledSession.status == "scheduled",
            ScheduledSession.scheduled_at == new_utc,
        )
        .first()
    )
    if conflict:
        raise HTTPException(status_code=409, detail="Another session is already scheduled at that time.")

    # Cancel stale pending reminders before scheduling fresh ones
    db.query(ScheduledNotification).filter(
        ScheduledNotification.session_id == session.id,
        ScheduledNotification.status == "pending",
    ).update({"status": "cancelled"})

    session.scheduled_at = new_utc
    session.timezone = target_tz

    user_orm = db.query(User).filter(User.id == current_user.id).first()
    if user_orm:
        _schedule_and_send_notifications(db, session=session, user=user_orm, now_utc=now_utc)

    db.commit()
    db.refresh(session)
    return _serialize_session(session)


@router.post("/sessions/{session_id}/cancel", response_model=Dict[str, Any])
def cancel_session(
    session_id: int,
    db: Session = Depends(deps.get_db),
    current_user: UserResponse = Depends(deps.get_current_user),
):
    session = (
        db.query(ScheduledSession)
        .filter(ScheduledSession.id == session_id, ScheduledSession.user_id == current_user.id)
        .first()
    )
    if session is None:
        raise HTTPException(status_code=404, detail="Scheduled session not found.")
    if session.status == "cancelled":
        return _serialize_session(session)
    if session.status == "completed":
        raise HTTPException(status_code=400, detail="Completed sessions cannot be cancelled.")

    session.status = "cancelled"
    db.query(ScheduledNotification).filter(
        ScheduledNotification.session_id == session.id,
        ScheduledNotification.status == "pending",
    ).update({"status": "cancelled"})
    db.commit()
    db.refresh(session)
    return _serialize_session(session)


@router.post("/sessions/{session_id}/complete", response_model=Dict[str, Any])
def complete_session(
    session_id: int,
    db: Session = Depends(deps.get_db),
    current_user: UserResponse = Depends(deps.get_current_user),
):
    session = (
        db.query(ScheduledSession)
        .filter(ScheduledSession.id == session_id, ScheduledSession.user_id == current_user.id)
        .first()
    )
    if session is None:
        raise HTTPException(status_code=404, detail="Scheduled session not found.")

    session.status = "completed"
    db.query(ScheduledNotification).filter(
        ScheduledNotification.session_id == session.id,
        ScheduledNotification.status == "pending",
    ).update({"status": "cancelled"})
    db.commit()
    db.refresh(session)
    return _serialize_session(session)


def verify_worker_token(x_worker_token: Optional[str] = Header(default=None, alias="X-Worker-Token")) -> None:
    expected = os.getenv("SCHEDULER_WORKER_SECRET", "").strip()
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Scheduler worker credential is not configured.",
        )
    if not x_worker_token or not hmac.compare_digest(x_worker_token, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing worker credential.",
        )


@router.post("/reminders/process", response_model=Dict[str, Any])
def process_due_reminders(
    db: Session = Depends(deps.get_db),
    _: None = Depends(verify_worker_token),
):
    return process_due_reminders_batch(db)


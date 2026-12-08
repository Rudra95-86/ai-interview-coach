import argparse
import asyncio
from datetime import datetime, timedelta, timezone
import logging
import os
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo
from sqlalchemy.orm import Session

from app.db.database import SessionLocal
from app.models.scheduler import ScheduledNotification, ScheduledSession
from app.models.user import User
from app.services.email_service import (
    build_session_email_content,
    is_smtp_configured,
    send_session_email,
)

logger = logging.getLogger(__name__)


def process_due_reminders_batch(
    db: Session,
    *,
    now_utc: Optional[datetime] = None,
    batch_limit: int = 100,
) -> Dict[str, Any]:
    """Atomically claim and process due reminders across concurrent workers."""
    now = now_utc or datetime.now(timezone.utc)
    stale_cutoff = now - timedelta(minutes=5)
    expired_session_cutoff = now - timedelta(minutes=15)

    # 1. Recover notifications left in 'processing' if a previous worker crashed
    recovered_count = (
        db.query(ScheduledNotification)
        .filter(
            ScheduledNotification.status == "processing",
            ScheduledNotification.scheduled_for <= stale_cutoff,
        )
        .update({"status": "pending"}, synchronize_session=False)
    )

    # 2. Cancel or expire reminders for non-active or already-passed sessions
    stale_notifs = (
        db.query(ScheduledNotification)
        .join(ScheduledSession, ScheduledSession.id == ScheduledNotification.session_id)
        .filter(
            ScheduledNotification.status == "pending",
            (ScheduledSession.status != "scheduled")
            | (ScheduledSession.scheduled_at <= expired_session_cutoff),
        )
        .all()
    )
    expired_count = 0
    for sn in stale_notifs:
        sn.status = "cancelled" if sn.session.status != "scheduled" else "expired"
        expired_count += 1
    if expired_count:
        db.commit()

    # 3. Claim due pending reminders atomically
    query = (
        db.query(ScheduledNotification)
        .join(ScheduledSession, ScheduledSession.id == ScheduledNotification.session_id)
        .filter(
            ScheduledNotification.status == "pending",
            ScheduledNotification.scheduled_for <= now,
            ScheduledSession.status == "scheduled",
            ScheduledSession.scheduled_at > expired_session_cutoff,
        )
        .order_by(ScheduledNotification.scheduled_for.asc())
        .limit(batch_limit)
    )
    if db.bind and db.bind.dialect.name == "postgresql":
        query = query.with_for_update(skip_locked=True)

    candidates = query.all()
    claimed_ids: List[int] = []
    for cand in candidates:
        updated = (
            db.query(ScheduledNotification)
            .filter(
                ScheduledNotification.id == cand.id,
                ScheduledNotification.status == "pending",
            )
            .update({"status": "processing"}, synchronize_session=False)
        )
        if updated == 1:
            claimed_ids.append(cand.id)
    db.commit()

    processed = 0
    sent_count = 0
    failed_count = 0
    skipped_count = 0

    for nid in claimed_ids:
        notif = db.query(ScheduledNotification).filter(ScheduledNotification.id == nid).first()
        if not notif or not notif.session or notif.session.status != "scheduled":
            if notif:
                notif.status = "cancelled"
                db.commit()
            continue

        if notif.channel == "in_app":
            notif.status = "sent"
            notif.sent_at = now
            processed += 1
            sent_count += 1
            db.commit()
            continue

        if notif.channel == "email":
            user_orm = db.query(User).filter(User.id == notif.user_id).first()
            if not user_orm:
                notif.status = "failed"
                notif.error_message = "Recipient user not found."
                failed_count += 1
                db.commit()
                continue

            session = notif.session
            tz = ZoneInfo(session.timezone or "UTC")
            sched_utc = (
                session.scheduled_at.replace(tzinfo=timezone.utc)
                if session.scheduled_at.tzinfo is None
                else session.scheduled_at.astimezone(timezone.utc)
            )
            formatted_time = sched_utc.astimezone(tz).strftime("%b %d, %Y at %I:%M %p")
            subj, body = build_session_email_content(
                event_kind=notif.notification_type,
                target_role=session.target_role,
                category=session.interview_category,
                difficulty=session.difficulty,
                duration_minutes=session.duration_minutes,
                formatted_time=formatted_time,
                timezone_name=session.timezone,
                focus_areas=session.focus_areas or [],
                session_id=session.id,
            )
            res = send_session_email(to_email=user_orm.email, subject=subj, body_text=body)
            notif.status = res.status
            notif.error_message = res.detail
            if res.status == "sent":
                notif.sent_at = now
                sent_count += 1
            elif res.status == "skipped_unconfigured":
                skipped_count += 1
            else:
                failed_count += 1
            processed += 1
            db.commit()

    summary = {
        "processed": processed,
        "sent": sent_count,
        "skipped_unconfigured": skipped_count,
        "failed": failed_count,
        "recovered": recovered_count,
        "expired_or_cancelled": expired_count,
        "smtp_configured": is_smtp_configured(),
    }
    if any((processed, recovered_count, expired_count, failed_count)):
        logger.info(
            "Reminder batch summary: processed=%d sent=%d skipped_unconfigured=%d failed=%d recovered=%d expired_or_cancelled=%d",
            processed,
            sent_count,
            skipped_count,
            failed_count,
            recovered_count,
            expired_count,
        )
    return summary


async def run_reminder_worker_loop(stop_event: asyncio.Event, interval_seconds: int = 60) -> None:
    """In-process background worker loop for periodic due reminder dispatch."""
    while not stop_event.is_set():
        db = SessionLocal()
        try:
            process_due_reminders_batch(db)
        except Exception as exc:
            logger.warning("Reminder worker iteration failed: %s", type(exc).__name__)
            db.rollback()
        finally:
            db.close()

        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
        except asyncio.TimeoutError:
            continue


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process due Smart Scheduler reminders.")
    parser.add_argument("--once", action="store_true", help="Run a single batch and exit.")
    args = parser.parse_args()
    session_db = SessionLocal()
    try:
        result = process_due_reminders_batch(session_db)
        print(result)
    finally:
        session_db.close()


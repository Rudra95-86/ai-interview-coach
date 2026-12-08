from datetime import datetime
from typing import Any, Dict, List, Optional
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func
from app.db.database import Base


class ScheduledSession(Base):
    __tablename__ = "scheduled_sessions"
    __table_args__ = (
        UniqueConstraint("user_id", "idempotency_key", name="uq_scheduled_sessions_user_idempotency"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    source_interview_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("interviews.id", ondelete="SET NULL"), nullable=True, index=True
    )

    target_role: Mapped[str] = mapped_column(String(150), nullable=False)
    interview_category: Mapped[str] = mapped_column(String(50), nullable=False)
    difficulty: Mapped[str] = mapped_column(String(80), nullable=False)
    experience_level: Mapped[str] = mapped_column(String(80), default="Mid-level (3-5 years)")
    duration_minutes: Mapped[int] = mapped_column(Integer, default=30)
    focus_areas: Mapped[Optional[List[str]]] = mapped_column(JSON, nullable=True)
    rationale: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    scheduled_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    timezone: Mapped[str] = mapped_column(String(64), default="UTC")
    status: Mapped[str] = mapped_column(String(32), default="scheduled", index=True)  # scheduled, completed, cancelled
    idempotency_key: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), onupdate=func.now(), nullable=True)

    notifications = relationship(
        "ScheduledNotification",
        back_populates="session",
        cascade="all, delete-orphan",
    )


class ScheduledNotification(Base):
    __tablename__ = "scheduled_notifications"
    __table_args__ = (
        UniqueConstraint("session_id", "notification_type", "channel", name="uq_sched_notif_dedupe"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("scheduled_sessions.id", ondelete="CASCADE"), index=True
    )
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)

    notification_type: Mapped[str] = mapped_column(String(40), nullable=False)  # approval_confirmation, reminder_24h, reminder_1h
    channel: Mapped[str] = mapped_column(String(20), nullable=False)  # email, in_app
    scheduled_for: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), default="pending", index=True)  # pending, sent, skipped_unconfigured, failed, cancelled
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    sent_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    session = relationship("ScheduledSession", back_populates="notifications")


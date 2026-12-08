from datetime import datetime, timezone
from typing import List, Literal, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from pydantic import BaseModel, Field, field_validator


class ScheduleApproveRequest(BaseModel):
    source_interview_id: Optional[int] = None
    target_role: str = Field(..., min_length=1, max_length=150)
    interview_category: Literal["Behavioral", "Technical", "Mixed"]
    difficulty: str = Field(..., min_length=1, max_length=80)
    experience_level: str = Field(default="Mid-level (3-5 years)", max_length=80)
    duration_minutes: int = Field(default=30, ge=15, le=90)
    focus_areas: List[str] = Field(default_factory=list)
    rationale: Optional[str] = None
    scheduled_at: datetime
    timezone: str = Field(default="UTC", max_length=64)
    idempotency_key: Optional[str] = Field(default=None, max_length=128)

    @field_validator("timezone")
    @classmethod
    def validate_tz(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Invalid IANA timezone: {v}") from exc
        return v


class ScheduleRescheduleRequest(BaseModel):
    scheduled_at: datetime
    timezone: Optional[str] = Field(default=None, max_length=64)

    @field_validator("timezone")
    @classmethod
    def validate_optional_tz(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        try:
            ZoneInfo(v)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Invalid IANA timezone: {v}") from exc
        return v


def normalize_to_utc(dt: datetime, tz_name: str) -> datetime:
    tz = ZoneInfo(tz_name)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=tz).astimezone(timezone.utc)
    return dt.astimezone(timezone.utc)


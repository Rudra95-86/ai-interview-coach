from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class UserBase(BaseModel):
    email: EmailStr


class UserCreate(UserBase):
    password: str


class UserProfileUpdate(BaseModel):
    full_name: str = Field(..., min_length=1, max_length=150)

    @field_validator("full_name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Full name cannot be empty.")
        return cleaned


class PasswordChangeRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=8, max_length=128)


class AccountDeleteRequest(BaseModel):
    password: str = Field(..., min_length=1, max_length=128)


class NotificationPreferences(BaseModel):
    in_app_interview_reminders: bool = True
    in_app_training_reminders: bool = True
    in_app_weekly_summaries: bool = True
    in_app_product_updates: bool = False
    email_notifications: bool = False


class SchedulingAvailabilityPreferences(BaseModel):
    preferred_days: List[Literal["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]] = Field(
        default_factory=list
    )
    time_windows: List[str] = Field(default_factory=list)  # e.g. ["18:00-20:00"]
    preferred_duration_minutes: int = Field(default=30, ge=15, le=90)
    timezone: str = Field(default="UTC", max_length=64)
    reminder_24h: bool = True
    reminder_1h: bool = True
    email_reminders: bool = True

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Invalid IANA timezone: {value}") from exc
        return value


class UserPreferencesUpdate(BaseModel):
    preferred_role: Optional[str] = Field(default=None, max_length=150)
    experience_level: Optional[str] = Field(default=None, max_length=100)
    default_category: Optional[Literal["Behavioral", "Technical", "Mixed"]] = None
    default_difficulty: Optional[str] = Field(default=None, max_length=100)
    preferred_mode: Optional[Literal["ai_interviewer", "self_paced"]] = None
    preferred_personality: Optional[Literal["professional", "friendly", "challenging", "technical"]] = None
    speech_language: Optional[str] = Field(default=None, max_length=20)
    preferred_mic_id: Optional[str] = Field(default=None, max_length=255)
    preferred_camera_id: Optional[str] = Field(default=None, max_length=255)
    reduce_motion: Optional[bool] = None
    high_contrast: Optional[bool] = None
    font_size: Optional[Literal["small", "medium", "large"]] = None
    notifications: Optional[NotificationPreferences] = None
    availability: Optional[SchedulingAvailabilityPreferences] = None


class UserResponse(UserBase):
    id: int
    full_name: Optional[str] = None
    is_active: bool
    is_admin: bool
    created_at: datetime
    preferences: Optional[Dict[str, Any]] = None

    model_config = ConfigDict(from_attributes=True)

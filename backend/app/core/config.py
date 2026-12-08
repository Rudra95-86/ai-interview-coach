import logging
import os
from pydantic_settings import BaseSettings

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    SECRET_KEY: str = os.getenv("SECRET_KEY", "dev_secret_key")
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", 1440))
    MAX_RESUME_UPLOAD_BYTES: int = int(os.getenv("MAX_RESUME_UPLOAD_BYTES", 10 * 1024 * 1024))


def validate_runtime_configuration() -> list[str]:
    """Validate critical security and scheduler configuration at startup."""
    warnings: list[str] = []
    env = os.getenv("ENVIRONMENT", "development").strip().lower()
    secret_key = os.getenv("SECRET_KEY", settings.SECRET_KEY).strip()
    worker_secret = os.getenv("SCHEDULER_WORKER_SECRET", "").strip()
    smtp_host = os.getenv("SMTP_HOST", "").strip()
    smtp_port_raw = os.getenv("SMTP_PORT", "587").strip()

    if not secret_key or secret_key == "dev_secret_key":
        msg = "SECRET_KEY is using the insecure development default."
        if env == "production":
            raise RuntimeError(msg)
        warnings.append(msg)

    if not worker_secret or len(worker_secret) < 16:
        msg = "SCHEDULER_WORKER_SECRET is unset or shorter than 16 characters; /reminders/process is disabled."
        if env == "production":
            raise RuntimeError(msg)
        warnings.append(msg)

    if smtp_host:
        try:
            port = int(smtp_port_raw)
            if not (1 <= port <= 65535):
                raise ValueError("out of range")
        except ValueError as exc:
            raise RuntimeError("SMTP_PORT must be an integer between 1 and 65535.") from exc
    else:
        warnings.append("SMTP_HOST is unset; scheduler email delivery is disabled (in-app reminders active).")

    for w in warnings:
        logger.warning("[Config] %s", w)
    return warnings


settings = Settings()

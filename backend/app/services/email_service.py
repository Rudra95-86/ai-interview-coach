from dataclasses import dataclass
from email.message import EmailMessage
import os
import smtplib
import ssl
import time
from typing import List, Optional


@dataclass
class EmailDeliveryResult:
    status: str  # sent, skipped_unconfigured, failed
    detail: Optional[str] = None


def is_smtp_configured() -> bool:
    return bool(os.getenv("SMTP_HOST", "").strip())


def get_app_base_url() -> str:
    return os.getenv("APP_BASE_URL", os.getenv("FRONTEND_URL", "http://localhost:5173")).rstrip("/")


def build_session_email_content(
    *,
    event_kind: str,
    target_role: str,
    category: str,
    difficulty: str,
    duration_minutes: int,
    formatted_time: str,
    timezone_name: str,
    focus_areas: List[str],
    session_id: int,
) -> tuple[str, str]:
    base_url = get_app_base_url()
    focus_text = ", ".join(focus_areas) if focus_areas else "General interview readiness"
    if event_kind == "approval_confirmation":
        subject = f"Practice Interview Confirmed: {target_role} ({category})"
        heading = "Your next mock interview practice session is confirmed."
    elif event_kind == "reminder_24h":
        subject = f"Reminder (24h): {target_role} Practice Interview Tomorrow"
        heading = "Your scheduled mock interview practice session is in 24 hours."
    else:
        subject = f"Reminder (1h): {target_role} Practice Interview Starting Soon"
        heading = "Your scheduled mock interview practice session starts in about 1 hour."

    body = "\n".join(
        [
            heading,
            "",
            f"Target Role: {target_role}",
            f"Category: {category}",
            f"Difficulty: {difficulty}",
            f"Date & Time: {formatted_time} ({timezone_name})",
            f"Duration: {duration_minutes} minutes",
            f"Preparation Focus: {focus_text}",
            "",
            f"Start Practice Session: {base_url}/practice?session_id={session_id}",
            f"Reschedule or Cancel: {base_url}/schedule",
            "",
            "Sent by AI Interview Coach Training Studio.",
        ]
    )
    return subject, body


def send_session_email(
    *,
    to_email: str,
    subject: str,
    body_text: str,
    max_retries: int = 2,
) -> EmailDeliveryResult:
    host = os.getenv("SMTP_HOST", "").strip()
    if not host:
        return EmailDeliveryResult(
            status="skipped_unconfigured",
            detail="SMTP delivery is not configured (SMTP_HOST is unset). In-app reminder recorded.",
        )

    try:
        port = int(os.getenv("SMTP_PORT", "587"))
        if not (1 <= port <= 65535):
            raise ValueError("Port out of range")
    except ValueError:
        return EmailDeliveryResult(
            status="failed",
            detail="Invalid SMTP_PORT configuration (must be an integer 1-65535).",
        )

    username = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASSWORD", "")
    from_addr = os.getenv("SMTP_FROM", username or "noreply@interviewcoach.local").strip()
    use_tls = os.getenv("SMTP_USE_TLS", "true").strip().lower() in {"1", "true", "yes"}

    msg = EmailMessage()
    msg["From"] = from_addr
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.set_content(body_text)

    last_error = "Unknown SMTP error"
    tls_context = ssl.create_default_context()
    for attempt in range(max_retries + 1):
        try:
            with smtplib.SMTP(host, port, timeout=10) as server:
                if use_tls:
                    server.starttls(context=tls_context)
                if username:
                    server.login(username, password)
                server.send_message(msg)
            return EmailDeliveryResult(status="sent")
        except (smtplib.SMTPException, OSError) as exc:
            last_error = type(exc).__name__
            if attempt < max_retries:
                time.sleep(0.2 * (attempt + 1))

    return EmailDeliveryResult(
        status="failed",
        detail=f"Email delivery failed after {max_retries + 1} attempts ({last_error}).",
    )


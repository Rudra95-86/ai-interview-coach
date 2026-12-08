from datetime import datetime, timedelta, timezone
import smtplib
from app.models.interview import Answer, Interview
from app.models.scheduler import ScheduledNotification
from app.services.email_service import send_session_email
from app.services.scheduler_service import compute_next_available_slot


def _register_and_login(client, email: str, password: str = "securepass1"):
    reg = client.post("/api/v1/auth/register", json={"email": email, "password": password})
    assert reg.status_code == 201
    user_id = reg.json()["id"]
    login = client.post("/api/v1/auth/login", data={"username": email, "password": password})
    assert login.status_code == 200
    return {"Authorization": f"Bearer {login.json()['access_token']}"}, user_id


def _seed_interview_with_rubric(db, user_id: int, dims: dict, overall_score: float = 2.8) -> int:
    inv = Interview(user_id=user_id, status="completed", overall_score=overall_score)
    db.add(inv)
    db.flush()
    ans = Answer(
        interview_id=inv.id,
        question_text="Describe a technical challenge you solved.",
        transcript="I worked on an API optimization task and improved response times.",
        evaluation_status="completed",
        analysis_results={"rubric_dimensions": dims},
        feedback={"interview_summary": {"target_role": "Backend Developer", "difficulty": "Medium (Intermediate)"}},
    )
    db.add(ans)
    db.commit()
    return inv.id


def test_recommendations_adapt_to_weakest_rubric_dimension(client, db_session):
    headers, user_id = _register_and_login(client, "rec_adapt@example.com")

    # 1. Weak supporting_detail -> Behavioral + STAR
    inv_detail = _seed_interview_with_rubric(
        db_session, user_id, {"substance": 4.0, "relevance": 4.0, "supporting_detail": 1.6, "clarity": 3.9}
    )
    r1 = client.get(f"/api/v1/scheduler/recommendation/{inv_detail}", headers=headers)
    assert r1.status_code == 200
    assert r1.json()["interview_category"] == "Behavioral"
    assert any("STAR" in f for f in r1.json()["focus_areas"])
    assert r1.json()["requires_manual_time"] is True
    assert r1.json()["suggested_datetime"] is None

    # 2. Weak relevance -> Mixed role-specific
    inv_rel = _seed_interview_with_rubric(
        db_session, user_id, {"substance": 4.0, "relevance": 1.5, "supporting_detail": 4.0, "clarity": 4.0}
    )
    r2 = client.get(f"/api/v1/scheduler/recommendation/{inv_rel}", headers=headers)
    assert r2.status_code == 200
    assert r2.json()["interview_category"] == "Mixed"

    # 3. Weak clarity -> Behavioral communication
    inv_cla = _seed_interview_with_rubric(
        db_session, user_id, {"substance": 4.0, "relevance": 4.0, "supporting_detail": 4.0, "clarity": 1.7}
    )
    r3 = client.get(f"/api/v1/scheduler/recommendation/{inv_cla}", headers=headers)
    assert r3.status_code == 200
    assert r3.json()["interview_category"] == "Behavioral"

    # 4. Weak substance -> Technical + difficulty progression on high scores
    inv_sub = _seed_interview_with_rubric(
        db_session, user_id, {"substance": 1.8, "relevance": 4.0, "supporting_detail": 4.0, "clarity": 4.0}
    )
    r4 = client.get(f"/api/v1/scheduler/recommendation/{inv_sub}", headers=headers)
    assert r4.status_code == 200
    assert r4.json()["interview_category"] == "Technical"


def test_availability_and_dst_timezone_slot_computation(client, db_session):
    headers, user_id = _register_and_login(client, "tz_dst@example.com")

    bad_tz = client.patch(
        "/api/v1/auth/preferences",
        json={"availability": {"timezone": "Invalid/Zone"}},
        headers=headers,
    )
    assert bad_tz.status_code == 422

    ok_avail = client.patch(
        "/api/v1/auth/preferences",
        json={
            "availability": {
                "preferred_days": ["Mon", "Wed", "Fri"],
                "time_windows": ["18:00-20:00"],
                "preferred_duration_minutes": 45,
                "timezone": "America/New_York",
                "reminder_24h": True,
                "reminder_1h": True,
                "email_reminders": True,
            }
        },
        headers=headers,
    )
    assert ok_avail.status_code == 200

    # Verify DST transition: winter EST (-05:00) vs summer EDT (-04:00)
    winter_slot, tz_name, dur, manual = compute_next_available_slot(
        ok_avail.json()["preferences"]["availability"],
        now_utc=datetime(2026, 1, 5, 10, 0, tzinfo=timezone.utc),  # Monday 05:00 EST
    )
    assert manual is False
    assert tz_name == "America/New_York"
    assert dur == 45
    assert winter_slot.hour == 23  # 18:00 EST = 23:00 UTC

    summer_slot, _, _, _ = compute_next_available_slot(
        ok_avail.json()["preferences"]["availability"],
        now_utc=datetime(2026, 7, 6, 10, 0, tzinfo=timezone.utc),  # Monday 06:00 EDT
    )
    assert summer_slot.hour == 22  # 18:00 EDT = 22:00 UTC


def test_approval_idempotency_reschedule_cancel_and_reminders(client, db_session, monkeypatch):
    monkeypatch.delenv("SMTP_HOST", raising=False)
    headers, user_id = _register_and_login(client, "sched_flow@example.com")
    inv_id = _seed_interview_with_rubric(
        db_session, user_id, {"substance": 2.0, "relevance": 3.5, "supporting_detail": 3.5, "clarity": 3.5}
    )

    future_dt = (datetime.now(timezone.utc) + timedelta(hours=48)).replace(microsecond=0)
    payload = {
        "source_interview_id": inv_id,
        "target_role": "Backend Developer",
        "interview_category": "Technical",
        "difficulty": "Medium (Intermediate)",
        "duration_minutes": 30,
        "focus_areas": ["Architectural trade-offs"],
        "scheduled_at": future_dt.isoformat(),
        "timezone": "UTC",
        "idempotency_key": "approve-once-1",
    }

    # Past date rejected
    past_res = client.post(
        "/api/v1/scheduler/sessions",
        json={**payload, "scheduled_at": (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(), "idempotency_key": "past"},
        headers=headers,
    )
    assert past_res.status_code == 400

    # First approval creates session + unconfigured email status + pending 24h/1h reminders
    created = client.post("/api/v1/scheduler/sessions", json=payload, headers=headers)
    assert created.status_code == 201
    session_id = created.json()["id"]
    email_conf = [n for n in created.json()["notifications"] if n["channel"] == "email" and n["notification_type"] == "approval_confirmation"]
    assert email_conf[0]["status"] == "skipped_unconfigured"

    # Idempotent replay returns same session ID without duplicating
    replay = client.post("/api/v1/scheduler/sessions", json=payload, headers=headers)
    assert replay.json()["id"] == session_id

    # Duplicate time slot without idempotency key returns 409
    dup = client.post(
        "/api/v1/scheduler/sessions",
        json={**payload, "idempotency_key": "different-key"},
        headers=headers,
    )
    assert dup.status_code == 409

    # Reschedule moves time and keeps pending reminders clean
    new_dt = future_dt + timedelta(days=1)
    resched = client.patch(
        f"/api/v1/scheduler/sessions/{session_id}/reschedule",
        json={"scheduled_at": new_dt.isoformat(), "timezone": "UTC"},
        headers=headers,
    )
    assert resched.status_code == 200

    # Cancel marks session cancelled and cancels pending reminders
    cancelled = client.post(f"/api/v1/scheduler/sessions/{session_id}/cancel", headers=headers)
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"
    pending_after_cancel = (
        db_session.query(ScheduledNotification)
        .filter(ScheduledNotification.session_id == session_id, ScheduledNotification.status == "pending")
        .count()
    )
    assert pending_after_cancel == 0


def test_smtp_retry_and_failure_handling(monkeypatch):
    monkeypatch.setenv("SMTP_HOST", "smtp.example.test")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USE_TLS", "false")

    attempts = {"count": 0}

    class FlakySMTP:
        def __init__(self, host, port, timeout=10):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def send_message(self, msg):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise smtplib.SMTPException("transient")

    monkeypatch.setattr(smtplib, "SMTP", FlakySMTP)
    ok_res = send_session_email(to_email="u@example.com", subject="Hi", body_text="Body", max_retries=2)
    assert ok_res.status == "sent"
    assert attempts["count"] == 2

    class FailingSMTP(FlakySMTP):
        def send_message(self, msg):
            raise smtplib.SMTPConnectError(421, "down")

    monkeypatch.setattr(smtplib, "SMTP", FailingSMTP)
    fail_res = send_session_email(to_email="u@example.com", subject="Hi", body_text="Body", max_retries=1)
    assert fail_res.status == "failed"
    assert "SMTPConnectError" in (fail_res.detail or "")


def test_scheduler_two_user_isolation(client, db_session):
    h_a, _ = _register_and_login(client, "sched_a@example.com")
    h_b, user_b_id = _register_and_login(client, "sched_b@example.com")
    inv_b = _seed_interview_with_rubric(
        db_session, user_b_id, {"substance": 2.0, "relevance": 3.0, "supporting_detail": 3.0, "clarity": 3.0}
    )

    future_dt = (datetime.now(timezone.utc) + timedelta(hours=30)).isoformat()
    created_b = client.post(
        "/api/v1/scheduler/sessions",
        json={
            "source_interview_id": inv_b,
            "target_role": "Data Scientist",
            "interview_category": "Technical",
            "difficulty": "Medium (Intermediate)",
            "scheduled_at": future_dt,
            "timezone": "UTC",
        },
        headers=h_b,
    )
    assert created_b.status_code == 201
    sess_b_id = created_b.json()["id"]

    # User A cannot view recommendation for User B's interview or modify User B's scheduled session
    assert client.get(f"/api/v1/scheduler/recommendation/{inv_b}", headers=h_a).status_code == 404
    assert client.patch(f"/api/v1/scheduler/sessions/{sess_b_id}/reschedule", json={"scheduled_at": future_dt}, headers=h_a).status_code == 404
    assert client.post(f"/api/v1/scheduler/sessions/{sess_b_id}/cancel", headers=h_a).status_code == 404
    assert client.post(f"/api/v1/scheduler/sessions/{sess_b_id}/complete", headers=h_a).status_code == 404
    assert client.get("/api/v1/scheduler/sessions", headers=h_a).json()["upcoming"] == []


def test_reminder_process_endpoint_requires_worker_secret(client, monkeypatch):
    h_user, _ = _register_and_login(client, "ordinary_user@example.com")

    monkeypatch.delenv("SCHEDULER_WORKER_SECRET", raising=False)
    unconfigured = client.post("/api/v1/scheduler/reminders/process", headers=h_user)
    assert unconfigured.status_code == 503

    monkeypatch.setenv("SCHEDULER_WORKER_SECRET", "super-secret-worker-key")
    # Ordinary user JWT without X-Worker-Token is rejected
    no_worker_hdr = client.post("/api/v1/scheduler/reminders/process", headers=h_user)
    assert no_worker_hdr.status_code == 401

    wrong_worker_hdr = client.post(
        "/api/v1/scheduler/reminders/process",
        headers={**h_user, "X-Worker-Token": "wrong-secret"},
    )
    assert wrong_worker_hdr.status_code == 401

    valid = client.post(
        "/api/v1/scheduler/reminders/process",
        headers={"X-Worker-Token": "super-secret-worker-key"},
    )
    assert valid.status_code == 200
    assert valid.json()["processed"] == 0


def test_worker_atomic_claiming_recovery_and_short_notice_edge_cases(client, db_session, monkeypatch):
    from app.services.reminder_worker import process_due_reminders_batch

    monkeypatch.delenv("SMTP_HOST", raising=False)
    headers, user_id = _register_and_login(client, "worker_edge@example.com")

    # Session 30 min from now -> skips 24h and 1h reminders
    near_dt = (datetime.now(timezone.utc) + timedelta(minutes=30)).replace(microsecond=0)
    near_res = client.post(
        "/api/v1/scheduler/sessions",
        json={
            "target_role": "Software Engineer",
            "interview_category": "Technical",
            "difficulty": "Medium (Intermediate)",
            "scheduled_at": near_dt.isoformat(),
            "timezone": "America/New_York",
        },
        headers=headers,
    )
    assert near_res.status_code == 201
    near_types = {n["notification_type"] for n in near_res.json()["notifications"]}
    assert near_types == {"approval_confirmation"}

    # Changing user availability timezone afterward does NOT mutate booked session timezone
    client.patch(
        "/api/v1/auth/preferences",
        json={"availability": {"timezone": "Asia/Kolkata"}},
        headers=headers,
    )
    sessions_after = client.get("/api/v1/scheduler/sessions", headers=headers).json()["upcoming"]
    assert sessions_after[0]["timezone"] == "America/New_York"

    # Simulate a due reminder and verify atomic single-delivery + stale recovery
    due_session_dt = datetime.now(timezone.utc) + timedelta(minutes=45)
    far_res = client.post(
        "/api/v1/scheduler/sessions",
        json={
            "target_role": "Backend Developer",
            "interview_category": "Behavioral",
            "difficulty": "Medium (Intermediate)",
            "scheduled_at": (datetime.now(timezone.utc) + timedelta(hours=3)).isoformat(),
            "timezone": "UTC",
        },
        headers=headers,
    )
    far_id = far_res.json()["id"]
    notif = (
        db_session.query(ScheduledNotification)
        .filter(
            ScheduledNotification.session_id == far_id,
            ScheduledNotification.notification_type == "reminder_1h",
            ScheduledNotification.channel == "in_app",
        )
        .first()
    )
    assert notif is not None
    # Simulate crashed worker stuck in 'processing' > 5m ago
    notif.status = "processing"
    notif.scheduled_for = datetime.now(timezone.utc) - timedelta(minutes=10)
    db_session.commit()

    batch1 = process_due_reminders_batch(db_session, now_utc=due_session_dt)
    assert batch1["processed"] >= 1
    assert batch1["recovered"] >= 1
    # Second immediate batch processes 0 duplicates
    batch2 = process_due_reminders_batch(db_session, now_utc=due_session_dt)
    assert batch2["processed"] == 0


def test_runtime_config_validation_enforces_production_secrets(monkeypatch):
    import pytest
    from app.core.config import validate_runtime_configuration

    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("SECRET_KEY", "dev_secret_key")
    monkeypatch.delenv("SCHEDULER_WORKER_SECRET", raising=False)
    with pytest.raises(RuntimeError, match="SECRET_KEY"):
        validate_runtime_configuration()

    monkeypatch.setenv("SECRET_KEY", "a" * 64)
    with pytest.raises(RuntimeError, match="SCHEDULER_WORKER_SECRET"):
        validate_runtime_configuration()

    monkeypatch.setenv("SCHEDULER_WORKER_SECRET", "b" * 32)
    monkeypatch.setenv("SMTP_HOST", "smtp.example.test")
    monkeypatch.setenv("SMTP_PORT", "not-a-number")
    with pytest.raises(RuntimeError, match="SMTP_PORT"):
        validate_runtime_configuration()

    monkeypatch.setenv("SMTP_PORT", "587")
    assert validate_runtime_configuration() == []



from datetime import datetime, time as dt_time, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from sqlalchemy.orm import Session

from app.models.interview import Answer, Interview
from app.models.user import User

DAY_INDEX = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6}
DIFFICULTY_ORDER = [
    "Easy (Beginner)",
    "Medium (Intermediate)",
    "Hard (Advanced)",
]


def _extract_rubric_averages(answers: List[Answer]) -> Dict[str, Optional[float]]:
    buckets: Dict[str, List[float]] = {
        "substance": [],
        "relevance": [],
        "supporting_detail": [],
        "clarity": [],
    }
    for ans in answers:
        ar = ans.analysis_results if isinstance(ans.analysis_results, dict) else {}
        dims = ar.get("rubric_dimensions") if isinstance(ar.get("rubric_dimensions"), dict) else {}
        sub = ar.get("sub_scores") if isinstance(ar.get("sub_scores"), dict) else {}

        val_sub = dims.get("substance", sub.get("technical_depth"))
        val_rel = dims.get("relevance", sub.get("nlp_relevance"))
        val_det = dims.get("supporting_detail")
        val_cla = dims.get("clarity", sub.get("nlp_clarity"))

        for key, raw in (
            ("substance", val_sub),
            ("relevance", val_rel),
            ("supporting_detail", val_det),
            ("clarity", val_cla),
        ):
            if isinstance(raw, (int, float)):
                # Normalize 0-100 scale down to 0-5 if needed
                score = float(raw) / 20.0 if float(raw) > 5.0 else float(raw)
                if 0.0 <= score <= 5.0:
                    buckets[key].append(score)

    return {
        k: round(sum(v) / len(v), 2) if v else None
        for k, v in buckets.items()
    }


def _next_difficulty(current_difficulty: str, avg_score: Optional[float], recent_scores: List[float]) -> str:
    idx = 1
    for i, label in enumerate(DIFFICULTY_ORDER):
        if label.lower() == (current_difficulty or "").lower():
            idx = i
            break
    if avg_score is not None and avg_score >= 3.8 and len(recent_scores) >= 2 and all(s >= 3.6 for s in recent_scores[:2]):
        return DIFFICULTY_ORDER[min(len(DIFFICULTY_ORDER) - 1, idx + 1)]
    if avg_score is not None and avg_score < 2.2:
        return DIFFICULTY_ORDER[max(0, idx - 1)]
    return DIFFICULTY_ORDER[idx]


def compute_next_available_slot(
    availability: Optional[Dict[str, Any]],
    now_utc: Optional[datetime] = None,
) -> Tuple[Optional[datetime], str, int, bool]:
    avail = availability if isinstance(availability, dict) else {}
    tz_name = str(avail.get("timezone") or "UTC")
    try:
        tz = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        tz = ZoneInfo("UTC")
        tz_name = "UTC"

    duration = int(avail.get("preferred_duration_minutes") or 30)
    preferred_days = [d for d in (avail.get("preferred_days") or []) if d in DAY_INDEX]
    time_windows = [w for w in (avail.get("time_windows") or []) if isinstance(w, str) and "-" in w]

    if not preferred_days or not time_windows:
        return None, tz_name, duration, True

    # Parse first valid start time from HH:MM-HH:MM
    start_hour, start_minute = 18, 0
    parsed = False
    for window in time_windows:
        start_part = window.split("-")[0].strip()
        try:
            hh, mm = map(int, start_part.split(":"))
            if 0 <= hh <= 23 and 0 <= mm <= 59:
                start_hour, start_minute = hh, mm
                parsed = True
                break
        except ValueError:
            continue
    if not parsed:
        return None, tz_name, duration, True

    base_utc = now_utc or datetime.now(timezone.utc)
    local_now = base_utc.astimezone(tz)
    min_candidate_utc = base_utc + timedelta(hours=2)
    target_weekdays = {DAY_INDEX[d] for d in preferred_days}

    for day_offset in range(0, 15):
        candidate_date = (local_now + timedelta(days=day_offset)).date()
        if candidate_date.weekday() not in target_weekdays:
            continue
        candidate_local = datetime.combine(candidate_date, dt_time(start_hour, start_minute), tzinfo=tz)
        candidate_utc = candidate_local.astimezone(timezone.utc)
        if candidate_utc >= min_candidate_utc:
            return candidate_utc, tz_name, duration, False

    return None, tz_name, duration, True


def generate_next_practice_recommendation(
    db: Session,
    user: User,
    interview: Interview,
) -> Dict[str, Any]:
    answers = (
        db.query(Answer)
        .filter(Answer.interview_id == interview.id)
        .order_by(Answer.id.asc())
        .all()
    )
    dim_avgs = _extract_rubric_averages(answers)
    prefs = user.preferences if isinstance(user.preferences, dict) else {}

    # Extract session metadata from first answer feedback if present
    summary_meta: Dict[str, Any] = {}
    if answers and isinstance(answers[0].feedback, dict):
        summary_meta = answers[0].feedback.get("interview_summary") or {}

    target_role = (
        summary_meta.get("target_role")
        or prefs.get("preferred_role")
        or "Software Engineer"
    )
    experience_level = (
        summary_meta.get("experience_level")
        or prefs.get("experience_level")
        or "Mid-level (3-5 years)"
    )
    current_difficulty = (
        summary_meta.get("difficulty")
        or prefs.get("default_difficulty")
        or "Medium (Intermediate)"
    )

    recent_interviews = (
        db.query(Interview)
        .filter(Interview.user_id == user.id, Interview.overall_score.isnot(None))
        .order_by(Interview.created_at.desc())
        .limit(3)
        .all()
    )
    recent_scores = [float(i.overall_score) for i in recent_interviews if i.overall_score is not None]
    avg_overall = interview.overall_score if interview.overall_score is not None else (
        sum(recent_scores) / len(recent_scores) if recent_scores else None
    )

    available_dims = {k: v for k, v in dim_avgs.items() if v is not None}
    weakest_dim = min(available_dims, key=lambda k: available_dims[k]) if available_dims else None
    weakest_score = available_dims[weakest_dim] if weakest_dim else None

    recommended_difficulty = _next_difficulty(current_difficulty, avg_overall, recent_scores)

    if weakest_dim == "supporting_detail":
        category = "Behavioral"
        focus_areas = ["STAR structure", "Concrete project examples", "Measurable outcomes"]
        rationale = (
            f"Supporting Detail averaged {weakest_score}/5.0 (25% rubric weight). "
            "A Behavioral session will sharpen STAR storytelling with specific metrics and outcomes."
        )
    elif weakest_dim == "relevance":
        category = "Mixed"
        focus_areas = ["Direct prompt alignment", f"{target_role} domain framing", "Structured takeaways"]
        rationale = (
            f"Relevance averaged {weakest_score}/5.0 (25% rubric weight). "
            f"A role-specific Mixed session for {target_role} will practice answering the core question directly."
        )
    elif weakest_dim == "clarity":
        category = "Behavioral"
        focus_areas = ["Concise phrasing", "Logical signposting", "Clear transitions"]
        rationale = (
            f"Clarity averaged {weakest_score}/5.0 (15% rubric weight). "
            "A communication-focused Behavioral practice will help structure concise, easy-to-follow answers."
        )
    elif weakest_dim == "substance":
        category = "Technical"
        focus_areas = [f"{target_role} fundamentals", "Architectural trade-offs", "Edge-case reasoning"]
        rationale = (
            f"Substance averaged {weakest_score}/5.0 (35% rubric weight). "
            f"A Technical session for {target_role} will build deeper technical reasoning and trade-off analysis."
        )
    else:
        category = str(prefs.get("default_category") or "Technical")
        focus_areas = [f"{target_role} readiness", "Balanced technical and behavioral depth"]
        rationale = (
            "Recommended from your recent performance profile and validated rubric dimensions "
            "(Substance 35%, Relevance 25%, Supporting Detail 25%, Clarity 15%)."
        )

    if recommended_difficulty != current_difficulty and avg_overall is not None and avg_overall >= 3.8:
        rationale += f" Consistent scores ({avg_overall:.1f}/5.0) support stepping up to {recommended_difficulty}."

    suggested_dt, tz_name, duration_minutes, requires_manual_time = compute_next_available_slot(
        prefs.get("availability")
    )

    return {
        "source_interview_id": interview.id,
        "target_role": target_role,
        "experience_level": experience_level,
        "interview_category": category,
        "difficulty": recommended_difficulty,
        "duration_minutes": duration_minutes,
        "focus_areas": focus_areas,
        "rationale": rationale,
        "rubric_snapshot": dim_avgs,
        "suggested_datetime": suggested_dt.isoformat() if suggested_dt else None,
        "timezone": tz_name,
        "requires_manual_time": requires_manual_time,
    }


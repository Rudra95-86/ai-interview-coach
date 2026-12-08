import asyncio
import io
import json
import pytest
from app.api import deps
from app.api.v1.endpoints import interviews
from app.main import app
from app.models import Answer, Interview, User
from app.services import ai_grader, gemini_client, local_evaluator
from google.genai.errors import APIError


def _setup_user(db_session, email="instant_gemini_test@example.com"):
    user = User(email=email, hashed_password="test-hashed-password")
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    app.dependency_overrides[deps.get_current_user] = lambda: user
    return user


def _fail_on_gemini_call(**kwargs):
    raise AssertionError("Gemini was invoked during an operation that must make zero Gemini calls!")


def test_1_create_interview_makes_zero_gemini_calls(client, db_session, monkeypatch):
    """Requirement 1: Creating an interview makes zero Gemini calls."""
    monkeypatch.setattr(gemini_client, "generate_content_with_retries", _fail_on_gemini_call)
    monkeypatch.setattr(ai_grader, "generate_content_with_retries", _fail_on_gemini_call)
    monkeypatch.setattr(interviews, "generate_content_with_retries", _fail_on_gemini_call)
    user = _setup_user(db_session, "create_interview_zero_gemini@example.com")

    # Creating dynamic questions / interview
    response = client.post(
        "/api/v1/interviews/generate-questions",
        json={
            "job_description": "Seeking a Backend Engineer proficient in Python, FastAPI, and PostgreSQL.",
            "resume_text": "Experienced Python software engineer building microservices with FastAPI and relational databases.",
            "target_role": "Backend Engineer",
            "experience_level": "mid",
            "interview_type": "technical",
            "difficulty": "mid",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "questions" in data
    assert len(data["questions"]) > 0


def test_2_submitting_answer_makes_zero_gemini_calls(client, db_session, monkeypatch):
    """Requirement 2: Submitting an answer makes zero Gemini calls."""
    monkeypatch.setattr(gemini_client, "generate_content_with_retries", _fail_on_gemini_call)
    monkeypatch.setattr(ai_grader, "generate_content_with_retries", _fail_on_gemini_call)
    user = _setup_user(db_session, "submit_answer_zero_gemini@example.com")

    # Submitting completed interview with answers
    response = client.post(
        "/api/v1/interviews/",
        json={
            "interview_type": "technical",
            "target_role": "Backend Engineer",
            "answers": [
                {
                    "question": "Explain database indexing and its trade-offs.",
                    "transcript": "Indexes use B-trees to speed up reads, but they add overhead to writes and use disk space.",
                    "duration_seconds": 30.0,
                },
                {
                    "question": "How do you handle connection pooling?",
                    "transcript": "We configure connection pools in SQLAlchemy with pool_size and max_overflow to avoid exhaustion.",
                    "duration_seconds": 25.0,
                },
            ],
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "id" in data
    assert len(data["answer_ids"]) == 2


def test_3_uploading_recording_makes_zero_gemini_calls(client, db_session, monkeypatch):
    """Requirement 3: Uploading a recording makes zero Gemini calls."""
    monkeypatch.setattr(gemini_client, "generate_content_with_retries", _fail_on_gemini_call)
    monkeypatch.setattr(ai_grader, "generate_content_with_retries", _fail_on_gemini_call)
    user = _setup_user(db_session, "upload_recording_zero_gemini@example.com")

    interview = Interview(user_id=user.id)
    db_session.add(interview)
    db_session.commit()

    answer = Answer(
        interview_id=interview.id,
        question_text="How do you debug an issue?",
        transcript="I check logs, reproduce the issue, and use tests.",
        evaluation_status="queued",
    )
    db_session.add(answer)
    db_session.commit()

    # Upload recording with audio/video file
    dummy_video = io.BytesIO(b"fake-webm-video-content")
    response = client.post(
        f"/api/v1/interviews/{interview.id}/answers/{answer.id}/recording",
        files={"recording": ("answer.webm", dummy_video, "video/webm")},
        data={"analyze_visual": "false"},
    )
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["score"] is not None


def test_4_opening_and_refreshing_results_makes_zero_gemini_calls(client, db_session, monkeypatch):
    """Requirement 4: Opening and refreshing Results makes zero Gemini calls."""
    monkeypatch.setattr(gemini_client, "generate_content_with_retries", _fail_on_gemini_call)
    monkeypatch.setattr(ai_grader, "generate_content_with_retries", _fail_on_gemini_call)
    user = _setup_user(db_session, "results_zero_gemini@example.com")

    interview = Interview(user_id=user.id, overall_score=4.2)
    db_session.add(interview)
    db_session.commit()

    answer = Answer(
        interview_id=interview.id,
        question_text="Describe React reconciliation.",
        transcript="React uses the Virtual DOM and diffing algorithm to minimize actual DOM updates.",
        analysis_results={"score": 4.2, "metrics": {"nlp_scores": {"clarity": 4.0, "relevance": 4.5}}},
        feedback={"evaluation_method": "transcript_heuristic", "strengths": ["Clear explanation"]},
        evaluation_status="completed",
    )
    db_session.add(answer)
    db_session.commit()

    # Call GET twice (opening and refreshing)
    for _ in range(2):
        response = client.get(f"/api/v1/interviews/{interview.id}")
        assert response.status_code == 200
        report = response.json()
        assert report["id"] == interview.id
        assert report["overall_score"] is not None
        assert report["gemini_review_status"] in {"not_requested", "partial", "completed"}


def test_5_local_evaluation_completes_without_credentials_or_network():
    """Requirement 5: Local evaluation completes without Gemini credentials or external network access."""
    # Test local_evaluator directly
    answers = [
        {
            "question": "What is dependency injection?",
            "transcript": "Dependency injection is a pattern where an object receives its dependencies from an external source rather than creating them directly.",
            "duration_seconds": 20.0,
        },
        {
            "question": "Describe a difficult bug you fixed.",
            "transcript": "Our API was deadlocking under load. I inspected the database locks, found circular transaction dependencies, and reordered the updates.",
            "duration_seconds": 45.0,
        },
    ]

    result = local_evaluator.evaluate_interview_locally(answers, difficulty="mid")
    assert result["overall_score"] > 0.0
    assert len(result["answer_scores"]) == 2
    assert len(result["answer_feedback"]) == 2
    assert result["evaluation_method"] == "transcript_heuristic"
    # Structure assessed is False (honestly indicated)
    assert result["answer_feedback"][0]["accuracy_assessment"]["status"] == "not_assessed"
    assert "not available for this answer" in result["answer_feedback"][0]["accuracy_assessment"]["explanation"]


def test_6_manual_review_endpoint_triggers_gemini(client, db_session, monkeypatch):
    """Requirement 6: Clicking Re-run AI review triggers the dedicated manual review endpoint."""
    user = _setup_user(db_session, "manual_review_triggers@example.com")

    interview = Interview(user_id=user.id)
    db_session.add(interview)
    db_session.commit()

    answer = Answer(
        interview_id=interview.id,
        question_text="How do you handle microservice communication?",
        transcript="We use gRPC for internal low-latency synchronous calls and Kafka for event-driven asynchronous messaging.",
        analysis_results={"score": 3.5, "metrics": {}},
        feedback={"evaluation_method": "transcript_heuristic"},
        evaluation_status="completed",
    )
    db_session.add(answer)
    db_session.commit()

    called = False

    async def fake_consolidated(answers_payload):
        nonlocal called
        called = True
        return {
            "overall_score": 4.5,
            "answer_scores": [4.5],
            "evaluation_method": "gemini",
            "answer_feedback": [
                {
                    "evaluation_method": "gemini",
                    "what_worked": ["Clear distinction between sync and async"],
                    "what_to_improve": ["Discuss circuit breakers or failure modes"],
                    "score_breakdown": {"relevance": 4.5, "substance": 4.5, "supporting_detail": 4.5, "clarity": 4.5},
                    "accuracy_assessment": {"status": "verified", "explanation": "Architectural patterns are sound."},
                }
            ],
            "sub_scores": {"relevance": 4.5, "substance": 4.5},
            "strengths": ["Strong architectural understanding"],
            "improvements": ["Add resilience considerations"],
            "next_steps": ["Review resilience patterns"],
            "limitations": [],
        }

    monkeypatch.setattr(interviews, "evaluate_interview_answers_consolidated", fake_consolidated)

    response = client.post(f"/api/v1/interviews/{interview.id}/review")
    assert response.status_code == 200
    assert called is True
    res_data = response.json()
    assert res_data["status"] == "completed"

    # Verify interview was updated in DB
    db_session.refresh(answer)
    assert answer.analysis_results["score"] == 4.5
    assert answer.feedback["evaluation_method"] == "gemini"
    assert answer.feedback["accuracy_assessment"]["status"] == "verified"


def test_7_manual_review_consolidated_batching(monkeypatch):
    """Requirement 7: The manual endpoint sends a consolidated request or bounded batches."""
    gemini_requests = []

    def fake_gemini_generate(**kwargs):
        gemini_requests.append(kwargs)
        contents = kwargs.get("contents", "")
        num_answers = contents.count("Question:")
        response_json = {
            "overall_score": 4.0,
            "answer_scores": [4.0] * num_answers,
            "sub_scores": {"nlp_relevance": 4.0, "nlp_clarity": 4.0, "speech_pacing": 4.0, "technical_depth": 4.0},
            "strengths": ["Good concept coverage"],
            "improvements": ["Elaborate on edge cases"],
            "next_steps": ["Practice more"],
            "limitations": [],
            "confidence_analysis": {"score": 4.0, "observations": ["Clear verbal flow"]},
            "answer_feedback": [
                {
                    "score_breakdown": {"relevance": 4.0, "substance": 4.0, "supporting_detail": 4.0, "clarity": 4.0},
                    "score_basis": "Grounded answer",
                    "what_worked": ["Relevant explanation"],
                    "what_to_improve": ["Provide more depth"],
                    "suggestion": "Add specific architectural details",
                    "structure": {"situation": False, "task": False, "action": False, "result": False},
                    "structure_applicable": False,
                    "accuracy_assessment": {"status": "consistent", "explanation": "Factually sound.", "claims_to_verify": []},
                    "verbal_confidence_score": 4.0,
                    "verbal_confidence_observations": [],
                    "assessment_summary": "Solid response.",
                    "practice_task": "Review caching trade-offs.",
                    "retry_goal": "Elaborate on caching invalidation.",
                    "answer_outline": ["Definition", "Mechanism", "Trade-offs"],
                    "missing_concepts": [],
                    "evidence": [],
                }
                for i in range(num_answers)
            ],
        }
        return type("FakeResponse", (), {"text": json.dumps(response_json)})()

    monkeypatch.setattr(ai_grader, "generate_content_with_retries", fake_gemini_generate)

    # 10 answers (standard interview length)
    ten_answers = [
        {"question": f"Question {i}", "transcript": f"This is detailed answer {i} addressing the question."}
        for i in range(10)
    ]

    result = asyncio.run(ai_grader.evaluate_interview_answers_consolidated(ten_answers))
    # Exactly ONE consolidated Gemini request was sent for all 10 answers!
    assert len(gemini_requests) == 1
    assert result["evaluation_method"] == "gemini"
    assert len(result["answer_scores"]) == 10


def test_8_invalid_gemini_output_is_rejected_safely(monkeypatch):
    """Requirement 8: Invalid Gemini output is rejected safely without crashing or corrupting."""
    def fake_corrupt_gemini(**kwargs):
        return type("FakeResponse", (), {"text": "NOT A JSON OBJECT {{{ invalid"})()

    monkeypatch.setattr(ai_grader, "generate_content_with_retries", fake_corrupt_gemini)

    answers = [{"question": "What is REST?", "transcript": "REST is representational state transfer."}]
    result = asyncio.run(ai_grader.evaluate_interview_answers_consolidated(answers))

    # Safely falls back to local evaluation without crashing
    assert result["evaluation_method"] == "transcript_heuristic"
    assert result["overall_score"] is not None
    assert len(result["answer_scores"]) == 1


def test_9_rate_limit_or_overload_does_not_break_local_report(client, db_session, monkeypatch):
    """Requirement 9: A 429, 503, or 504 does not break the locally generated report."""
    user = _setup_user(db_session, "gemini_error_safety@example.com")

    interview = Interview(user_id=user.id, overall_score=3.8)
    db_session.add(interview)
    db_session.commit()

    answer = Answer(
        interview_id=interview.id,
        question_text="Explain container orchestration.",
        transcript="Kubernetes manages pods, replica sets, and deployments across nodes.",
        analysis_results={"score": 3.8, "metrics": {}},
        feedback={"evaluation_method": "transcript_heuristic"},
        evaluation_status="completed",
    )
    db_session.add(answer)
    db_session.commit()

    # Gemini throws 429 Rate Limit
    async def fake_429_consolidated(answers_payload):
        raise APIError(429, {"error": {"message": "Resource has been exhausted (rate limit)."}})

    monkeypatch.setattr(interviews, "evaluate_interview_answers_consolidated", fake_429_consolidated)

    response = client.post(f"/api/v1/interviews/{interview.id}/review")
    # Returns 429 with informative detail
    assert response.status_code == 429
    assert "Gemini service reported HTTP 429" in response.json()["detail"]

    # Local report remains intact and usable!
    get_res = client.get(f"/api/v1/interviews/{interview.id}")
    assert get_res.status_code == 200
    report = get_res.json()
    assert report["overall_score"] == 3.8
    assert report["assessment_coverage"]["evaluated_answers"] == 1


def test_10_duplicate_concurrent_review_submissions_handled_safely(client, db_session, monkeypatch):
    """Requirement 10: Duplicate review submissions are handled safely with concurrency protection."""
    user = _setup_user(db_session, "concurrency_review@example.com")

    interview = Interview(user_id=user.id)
    db_session.add(interview)
    db_session.commit()

    answer = Answer(
        interview_id=interview.id,
        question_text="What is partitioning?",
        transcript="Partitioning divides data into smaller chunks to improve query performance.",
        analysis_results={"score": 4.0, "metrics": {}},
        feedback={"evaluation_method": "transcript_heuristic"},
        evaluation_status="completed",
    )
    db_session.add(answer)
    db_session.commit()

    # Simulate an active review in progress
    with interviews._REVIEW_LOCK:
        interviews._ACTIVE_REVIEWS.add(interview.id)

    try:
        response = client.post(f"/api/v1/interviews/{interview.id}/review")
        assert response.status_code == 409
        assert "already in progress" in response.json()["detail"]
    finally:
        with interviews._REVIEW_LOCK:
            interviews._ACTIVE_REVIEWS.discard(interview.id)


def test_11_coverage_and_review_needed_counts_are_consistent(client, db_session):
    """Requirement 11: Coverage, scored-answer counts, and review-needed counts are consistent."""
    user = _setup_user(db_session, "consistent_counts@example.com")

    interview = Interview(user_id=user.id)
    db_session.add(interview)
    db_session.commit()

    # 3 locally scored answers, 0 missing transcripts
    for i in range(3):
        ans = Answer(
            interview_id=interview.id,
            question_text=f"Question {i}?",
            transcript=f"This is a valid answer for question {i}.",
            analysis_results={"score": 4.0, "metrics": {}},
            feedback={"evaluation_method": "transcript_heuristic"},
            evaluation_status="completed",
        )
        db_session.add(ans)
    db_session.commit()

    response = client.get(f"/api/v1/interviews/{interview.id}")
    assert response.status_code == 200
    report = response.json()
    coverage = report["assessment_coverage"]

    assert coverage["total_answers"] == 3
    assert coverage["evaluated_answers"] == 3
    # NOT 3 answers needing review! Exactly 0 answers needing review!
    assert coverage["answers_needing_review"] == 0
    assert coverage["coverage_percent"] == 100
    assert report["gemini_review_status"] == "not_requested"


def test_12_permission_and_authorization_enforced(client, db_session):
    """Requirement 12: Manual review endpoint verifies current user permission."""
    owner = User(email="owner@example.com", hashed_password="pw")
    attacker = User(email="attacker@example.com", hashed_password="pw")
    db_session.add_all([owner, attacker])
    db_session.commit()

    interview = Interview(user_id=owner.id)
    db_session.add(interview)
    db_session.commit()

    # Authenticated as attacker
    app.dependency_overrides[deps.get_current_user] = lambda: attacker
    response = client.post(f"/api/v1/interviews/{interview.id}/review")
    # Must be 404 Not Found (doesn't leak existence of another user's interview)
    assert response.status_code == 404

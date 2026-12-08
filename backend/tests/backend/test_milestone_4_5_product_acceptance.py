import asyncio
import io
import json
import hashlib
from pathlib import Path
import pytest
from sqlalchemy.orm import sessionmaker

from app.main import app
from app.models import Interview, Answer, User
from app.api import deps
from app.services.scoring_engine import PerformanceScoringEngine
from app.services.ai_grader import _SCORE_WEIGHTS
from app.services import ai_grader
from app.services import gemini_client
from app.api.v1.endpoints import interviews
from ml.feature_engineering import MODEL_FEATURES
from google.genai.errors import APIError


# -----------------------------------------------------------------------------
# 1. Complete Candidate Journey Tests (Steps 1 to 10)
# -----------------------------------------------------------------------------

def test_journey_step_1_registration_and_auth(client):
    """Step 1: Participant registration and authenticated access."""
    email = "candidate_m45@example.com"
    password = "SecurePassword123!"

    # Register
    reg_res = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    assert reg_res.status_code == 201, reg_res.text
    user_data = reg_res.json()
    assert user_data["email"] == email

    # Login
    login_res = client.post(
        "/api/v1/auth/login",
        data={"username": email, "password": password},
    )
    assert login_res.status_code == 200, login_res.text
    token_data = login_res.json()
    assert "access_token" in token_data
    token = token_data["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Verify protected route /me
    me_res = client.get("/api/v1/auth/me", headers=headers)
    assert me_res.status_code == 200
    assert me_res.json()["email"] == email


def test_journey_step_2_and_3_role_selection_and_question_generation(client):
    """Step 2 & 3: Role selection (canonical catalog) and 10-question generation."""
    # Search roles
    role_res = client.get("/api/v1/roles/search?q=Software")
    assert role_res.status_code == 200
    data = role_res.json()
    assert "roles" in data
    assert len(data["roles"]) > 0
    selected_role = data["roles"][0]["role"]

    # Generate 10 questions using local role question bank
    gen_res = client.post(
        "/api/v1/interviews/generate-questions",
        json={
            "interview_type": "Technical",
            "difficulty": "Medium",
            "target_role": selected_role,
            "experience_level": "mid",
            "job_description": "We are seeking a mid-level software engineer.",
            "resume_text": "5 years developing distributed systems in Python and Go.",
        },
    )
    assert gen_res.status_code == 200
    gen_data = gen_res.json()
    questions = gen_data["questions"]
    assert len(questions) == 10
    assert gen_data["generation_mode"] in ("role_question_bank", "context_fallback")
    assert all(isinstance(q, str) and len(q.strip()) > 0 for q in questions)


def test_journey_step_4_session_initiation_with_ten_questions(client, db_session):
    """Step 4: Interview session creation with 10 questions initialized."""
    user = User(id=301, email="interviewee_m45@example.com", hashed_password="pw")
    db_session.add(user)
    db_session.commit()
    app.dependency_overrides[deps.get_current_user] = lambda: user

    try:
        questions = [f"Question {i+1}: Explain concept {i+1}." for i in range(10)]

        session_res = client.post(
            "/api/v1/interviews/session",
            json={
                "target_role": "Backend Developer",
                "experience_level": "mid",
                "difficulty": "medium",
                "interview_type": "Technical",
                "questions": questions,
            },
        )
        assert session_res.status_code == 200
        session_data = session_res.json()
        session_id = session_data["session_id"]
        assert len(session_data["questions"]) == 10

        # Verify database state
        interview = db_session.query(Interview).filter(Interview.id == session_id).first()
        assert interview is not None
        assert len(interview.answers) == 10
        assert interview.status in ("in_progress", "pending")
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)


def test_journey_step_5_to_9_answer_submission_scoring_and_aggregation(client, db_session):
    """Steps 5-9: Answer progress saving, retry evaluation, local scoring, and overall aggregation."""
    user = User(id=302, email="applicant_m45@example.com", hashed_password="pw")
    db_session.add(user)
    db_session.commit()
    app.dependency_overrides[deps.get_current_user] = lambda: user

    try:
        # Create session with 3 questions for testing flow
        questions = [
            "Explain how database indexing works.",
            "How do you design a scalable microservices architecture?",
            "Describe a challenging bug you debugged.",
        ]
        session_res = client.post(
            "/api/v1/interviews/session",
            json={
                "target_role": "Backend Developer",
                "experience_level": "mid",
                "difficulty": "medium",
                "interview_type": "Technical",
                "questions": questions,
            },
        )
        assert session_res.status_code == 200
        session_id = session_res.json()["session_id"]

        # Fetch answer IDs from DB
        db_answers = db_session.query(Answer).filter(
            Answer.interview_id == session_id
        ).order_by(Answer.id.asc()).all()
        assert len(db_answers) == 3
        ans1_id, ans2_id, ans3_id = [a.id for a in db_answers]

        # Step 5: Save progress for Answer 1 via PUT session answer
        transcript_1 = (
            "Database indexing creates B-trees or hash tables on key columns to accelerate lookup queries "
            "from O(N) linear scans to O(log N) tree traversals. The trade-off is write overhead."
        )
        put_res = client.put(
            f"/api/v1/interviews/session/{session_id}/answer",
            json={
                "question_index": 0,
                "transcript": transcript_1,
                "duration_seconds": 45.0,
            },
        )
        assert put_res.status_code == 200

        # Now evaluate Answer 1 via retry endpoint
        eval_res1 = client.post(
            f"/api/v1/interviews/{session_id}/answers/{ans1_id}/retry",
            json={"transcript": transcript_1, "duration_seconds": 45.0},
        )
        assert eval_res1.status_code == 200
        ans1_resp = eval_res1.json()
        score1 = ans1_resp.get("retry_score") or ans1_resp.get("score")
        assert score1 is not None, f"Expected numeric score in response: {ans1_resp}"
        assert 1.0 <= score1 <= 5.0

        # Step 6: Direct evaluate for Answer 2
        transcript_2 = (
            "To design scalable microservices, I decouple domains using asynchronous messaging via Kafka, "
            "implement circuit breakers with Envoy, and deploy containerized services on Kubernetes."
        )
        eval_res2 = client.post(
            f"/api/v1/interviews/{session_id}/answers/{ans2_id}/retry",
            json={"transcript": transcript_2, "duration_seconds": 50.0},
        )
        assert eval_res2.status_code == 200
        ans2_resp = eval_res2.json()
        score2 = ans2_resp.get("retry_score") or ans2_resp.get("score")
        assert score2 is not None
        assert 1.0 <= score2 <= 5.0

        # Step 7: Transcript retry/edit for Answer 2
        edited_transcript_2 = transcript_2 + " We also apply database sharding and read replicas."
        retry_res = client.post(
            f"/api/v1/interviews/{session_id}/answers/{ans2_id}/retry",
            json={"transcript": edited_transcript_2, "duration_seconds": 55.0},
        )
        assert retry_res.status_code == 200
        retry_data = retry_res.json()
        score2_new = retry_data.get("retry_score") or retry_data.get("score")
        assert score2_new is not None
        assert 1.0 <= score2_new <= 5.0

        # Step 8: Evaluate Answer 3
        transcript_3 = "I resolved a memory leak in a service by profiling allocations with Valgrind."
        eval_res3 = client.post(
            f"/api/v1/interviews/{session_id}/answers/{ans3_id}/retry",
            json={"transcript": transcript_3, "duration_seconds": 35.0},
        )
        assert eval_res3.status_code == 200

        # Step 9: Retrieve completed interview and check aggregation
        interview_res = client.get(f"/api/v1/interviews/{session_id}")
        assert interview_res.status_code == 200
        res_data = interview_res.json()
        assert res_data["id"] == session_id
        assert res_data["overall_score"] is not None
        assert 1.0 <= res_data["overall_score"] <= 5.0
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)


def test_journey_step_10_results_persistence_across_reloads(client, db_session):
    """Step 10: Refreshing, reopening and retrieving completed interviews preserves all data."""
    user = User(id=303, email="persist_user@example.com", hashed_password="pw")
    db_session.add(user)
    db_session.commit()
    app.dependency_overrides[deps.get_current_user] = lambda: user

    try:
        interview = Interview(
            id=701,
            user_id=user.id,
            status="completed",
            overall_score=4.2,
        )
        db_session.add(interview)
        db_session.commit()

        answer = Answer(
            interview_id=interview.id,
            question_text="Explain CI/CD pipelines.",
            transcript="CI/CD automates testing and deployment using GitHub Actions.",
            feedback={
                "score": 4.2,
                "strengths": ["Clear automation focus"],
                "improvements": ["Mention canary deployments"],
                "rubric_breakdown": {
                    "substance": 4.0,
                    "relevance": 4.5,
                    "supporting_detail": 4.0,
                    "clarity": 4.5,
                },
            },
            analysis_results={
                "score": 4.2,
                "rubric": {
                    "dimension_scores": {
                        "substance": 4.0,
                        "relevance": 4.5,
                        "supporting_detail": 4.0,
                        "clarity": 4.5,
                    }
                },
            },
        )
        db_session.add(answer)
        db_session.commit()

        # Re-query multiple times (simulating reloads and reopening)
        for _ in range(3):
            res = client.get(f"/api/v1/interviews/{interview.id}")
            assert res.status_code == 200
            data = res.json()
            assert data["overall_score"] == 4.2
            assert len(data["answers"]) == 1
            ans = data["answers"][0]
            assert ans["score"] == 4.2
            assert ans["feedback"]["rubric_breakdown"]["substance"] == 4.0
            assert ans["feedback"]["rubric_breakdown"]["clarity"] == 4.5
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)


# -----------------------------------------------------------------------------
# 2. Failure & Recovery Edge Cases
# -----------------------------------------------------------------------------

def test_partial_interview_unanswered_questions_do_not_skew_overall_score(client, db_session):
    """Partial interview: Unanswered questions are excluded from arithmetic mean aggregation."""
    user = User(id=304, email="partial@example.com", hashed_password="pw")
    db_session.add(user)
    db_session.commit()
    app.dependency_overrides[deps.get_current_user] = lambda: user

    try:
        session_res = client.post(
            "/api/v1/interviews/session",
            json={
                "target_role": "QA Engineer",
                "experience_level": "entry",
                "difficulty": "easy",
                "interview_type": "Technical",
                "questions": [f"Q{i+1}" for i in range(5)],
            },
        )
        interview_id = session_res.json()["session_id"]
        db_answers = db_session.query(Answer).filter(Answer.interview_id == interview_id).all()

        # Only evaluate Q1 and Q2
        client.post(
            f"/api/v1/interviews/{interview_id}/answers/{db_answers[0].id}/retry",
            json={"transcript": "Detailed answer for question one about unit testing frameworks."},
        )
        client.post(
            f"/api/v1/interviews/{interview_id}/answers/{db_answers[1].id}/retry",
            json={"transcript": "Detailed answer for question two about integration test pipelines."},
        )

        get_res = client.get(f"/api/v1/interviews/{interview_id}")
        data = get_res.json()
        assert data["overall_score"] is not None

        # Verify arithmetic mean uses only the 2 completed answers
        db_int = db_session.query(Interview).filter(Interview.id == interview_id).first()
        scored = [a for a in db_int.answers if a.feedback and "score" in a.feedback]
        assert len(scored) == 2
        expected = round(sum(a.feedback["score"] for a in scored) / 2, 1)
        assert data["overall_score"] == pytest.approx(expected, abs=0.05)
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)


def test_empty_or_whitespace_transcript_handled_gracefully(client, db_session):
    """Submitting empty or whitespace transcript via retry rejects with 422 safely without crashing."""
    user = User(id=305, email="empty@example.com", hashed_password="pw")
    db_session.add(user)
    db_session.commit()
    app.dependency_overrides[deps.get_current_user] = lambda: user

    try:
        session_res = client.post(
            "/api/v1/interviews/session",
            json={
                "target_role": "QA Engineer",
                "experience_level": "entry",
                "difficulty": "easy",
                "interview_type": "Technical",
                "questions": ["What is regression testing?"],
            },
        )
        interview_id = session_res.json()["session_id"]
        ans_id = db_session.query(Answer).filter(Answer.interview_id == interview_id).first().id

        res = client.post(
            f"/api/v1/interviews/{interview_id}/answers/{ans_id}/retry",
            json={"transcript": "   "},
        )
        # Empty transcript is validated and rejected with HTTP 422
        assert res.status_code == 422
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)


def test_gemini_503_review_failure_preserves_local_report(client, db_session, monkeypatch):
    """When optional Gemini consolidated review fails with 503, local report remains intact."""
    user = User(id=306, email="gemini_fail@example.com", hashed_password="pw")
    db_session.add(user)
    db_session.commit()
    app.dependency_overrides[deps.get_current_user] = lambda: user

    try:
        interview = Interview(
            id=702,
            user_id=user.id,
            status="completed",
            overall_score=3.8,
        )
        db_session.add(interview)
        db_session.commit()

        answer = Answer(
            interview_id=interview.id,
            question_text="How do you handle a DDoS attack?",
            transcript="We configure rate limiting, employ cloud WAF, and distribute traffic via Anycast CDN.",
            analysis_results={"score": 3.8},
            feedback={
                "score": 3.8,
                "strengths": ["Solid mitigation tactics"],
                "improvements": ["Explain origin shielding"],
            },
        )
        db_session.add(answer)
        db_session.commit()

        # Monkeypatch gemini to raise 503 Overloaded
        def mock_flaky(**kwargs):
            raise APIError(503, {"error": {"message": "Service Unavailable - Overloaded"}})

        monkeypatch.setattr(ai_grader, "generate_content_with_retries", mock_flaky)

        review_res = client.post(f"/api/v1/interviews/{interview.id}/review")
        assert review_res.status_code == 503
        data = review_res.json()
        assert "overloaded" in data["detail"].lower() or "503" in data["detail"]

        # Confirm original score and answer feedback were preserved
        persisted = client.get(f"/api/v1/interviews/{interview.id}").json()
        assert persisted["overall_score"] == 3.8
        assert persisted["answers"][0]["score"] == 3.8
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)


# -----------------------------------------------------------------------------
# 3. Model Integrity, Privacy and Rubric Weights
# -----------------------------------------------------------------------------

def test_rubric_weights_strictly_enforced():
    """Verify rubric weights: Substance 35%, Relevance 25%, Supporting Detail 25%, Clarity 15%."""
    assert _SCORE_WEIGHTS["substance"] == 0.35
    assert _SCORE_WEIGHTS["relevance"] == 0.25
    assert _SCORE_WEIGHTS["supporting_detail"] == 0.25
    assert _SCORE_WEIGHTS["clarity"] == 0.15
    assert sum(_SCORE_WEIGHTS.values()) == pytest.approx(1.0, abs=1e-6)


def test_fer_vision_weight_strictly_zero_in_scoring():
    """Verify facial expression features have 0.0% weight in candidate score calculation."""
    # Production feature vector schema must not include facial expressions
    for feat_name in MODEL_FEATURES:
        assert "emotion" not in feat_name.lower()
        assert "fer" not in feat_name.lower()
        assert "expression" not in feat_name.lower()


def test_production_rf_model_is_blocked_as_unvalidated():
    """Verify the production Random Forest is flagged as unvalidated benchmark and blocked."""
    engine = PerformanceScoringEngine()
    assert engine.available is False
    assert engine.manifest.get("synthetic") is True
    assert engine.manifest.get("validation_status") == "production_validation_blocked_pending_human_ratings"
    with pytest.raises(RuntimeError, match="provenance is not verified as measured features with human ratings"):
        engine.calculate_score({"dummy": 1.0})


def test_model_artifact_sha256_checksums():
    """Verify integrity of all production and experimental model artifacts."""
    backend_dir = Path(__file__).resolve().parent.parent.parent
    models_dir = backend_dir / "models"

    artifacts = {
        "rf_model.pkl": "782354b2f9458eedcd5423cac5600b50cdc14b8cf9c629c96281d51e5370fa0e",
        "feature_pipeline.pkl": "0ee71c9eed0312ee8c69ca71aaef85600dd1ca597a02d79ecbde969b119432b5",
        "fer2013.onnx": "a8a6cea43359e7e2b91c6726eb4b94e9286054fee14328e6c590128247c79cbc",
        "fer2013_v2_leakage_free.onnx": "9c7d7f031a551ac0ec05eccd5b8e0fa66363decf9af03452a7a28d1891c3a595",
        "experimental/rf_experimental_model.pkl": "9a017b2152458dbb42367bf0a7258ba4e899ab2234f681510b74f4025b179763",
        "experimental/rf_experimental_mixed_model.pkl": "3eafe0e6c5091ce7cd8743456f1dd21cdc48f88b55316043d875e8bc1cd50e96",
    }

    for rel_path, expected_hash in artifacts.items():
        artifact_path = models_dir / rel_path
        assert artifact_path.exists(), f"Artifact missing: {artifact_path}"
        hasher = hashlib.sha256()
        with artifact_path.open("rb") as f:
            while chunk := f.read(8192):
                hasher.update(chunk)
        actual_hash = hasher.hexdigest()
        assert actual_hash == expected_hash, f"Hash mismatch for {rel_path}: {actual_hash} != {expected_hash}"

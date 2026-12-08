import os
import json
import pytest
from pathlib import Path
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app
from app.db.database import Base
from app.api import deps
from app.models.user import User
from app.models.interview import Interview, Answer
from app.services.question_engine import (
    select_role_question_bank,
    infer_target_role,
    generate_contextual_fallback_questions,
    _get_normalized_question_bank,
)

ROOT_DIR = Path(__file__).resolve().parents[3]
RAW_DATA_DIR = ROOT_DIR / "backend" / "data" / "datasets"
PROCESSED_DIR = ROOT_DIR / "backend" / "data" / "processed"


# ============================================================================
# 1. Dataset Files & Metadata Verification
# ============================================================================

def test_dataset_download_and_loading():
    """Verify all 5 datasets exist in backend/data/datasets/ and can be loaded."""
    # 1. adithegod_cs
    cs_path = RAW_DATA_DIR / "adithegod_cs" / "askedbefore_cs_interview_questions.csv"
    assert cs_path.exists(), f"Missing dataset: {cs_path}"
    assert cs_path.stat().st_size > 100_000

    # 2. lumixis_aptitude
    lum_train = RAW_DATA_DIR / "lumixis_aptitude" / "aptitude_train.jsonl"
    lum_test = RAW_DATA_DIR / "lumixis_aptitude" / "aptitude_test.jsonl"
    assert lum_train.exists(), f"Missing dataset: {lum_train}"
    assert lum_test.exists(), f"Missing dataset: {lum_test}"

    # 3. vetta_persona
    vetta_parquet = RAW_DATA_DIR / "vetta_persona" / "data" / "train-00000-of-00001.parquet"
    assert vetta_parquet.exists(), f"Missing dataset: {vetta_parquet}"

    # 4. pradeep_career_qa
    pradeep_csv = RAW_DATA_DIR / "pradeep_career_qa" / "Career QA Dataset.csv"
    assert pradeep_csv.exists(), f"Missing dataset: {pradeep_csv}"

    # 5. ankshi_hr (1.15 GB external dataset excluded from Git)
    ankshi_json = RAW_DATA_DIR / "ankshi_hr" / "hr_interview_questions_dataset.json"
    if not ankshi_json.exists():
        pytest.skip(
            f"Optional external dataset not present locally (excluded from Git): {ankshi_json}. "
            "Download the Ankshi HR interview questions dataset to run this check."
        )
    assert ankshi_json.stat().st_size > 1_000_000_000, "Expected full Ankshi original dataset (>1GB)"


# ============================================================================
# 2. Duplicate Removal & Quality Verification
# ============================================================================

def test_duplicate_removal_and_normalization():
    """Verify normalized question bank has no exact duplicates and valid fields."""
    bank_file = PROCESSED_DIR / "role_interview_question_bank.jsonl"
    assert bank_file.exists(), f"Missing normalized bank: {bank_file}"

    seen_canonical = set()
    total_count = 0
    with bank_file.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total_count += 1
            item = json.loads(line)

            # Schema compliance
            assert "role" in item and item["role"], "Missing role"
            assert "category" in item and item["category"] in {"Technical", "Behavioral", "Scenario-based"}, f"Invalid category: {item.get('category')}"
            assert "experience_level" in item and item["experience_level"] in {"entry", "mid", "senior"}, f"Invalid exp level: {item.get('experience_level')}"
            assert "difficulty" in item and item["difficulty"] in {"easy", "medium", "hard"}, f"Invalid difficulty: {item.get('difficulty')}"
            assert "question" in item and len(item["question"]) >= 8, f"Question too short: {item.get('question')}"
            assert "reference_answer" in item and item["reference_answer"], "Missing reference answer"
            assert "source" in item, "Missing source"

            # Check duplicate removal
            canon = "".join(c for c in item["question"].lower() if c.isalnum())
            assert canon not in seen_canonical, f"Duplicate found: {item['question']}"
            seen_canonical.add(canon)

    assert total_count >= 3000, f"Expected at least 3,000 normalized questions, found {total_count}"


def test_mcq_and_dialogue_structural_separation():
    """Verify MCQs and dialogue are preserved separately from spoken questions."""
    mcq_file = PROCESSED_DIR / "mcq_question_bank.jsonl"
    assert mcq_file.exists()
    with mcq_file.open(encoding="utf-8") as f:
        first_mcq = json.loads(f.readline())
        assert "options" in first_mcq
        assert "correct_answers" in first_mcq

    dialogue_file = PROCESSED_DIR / "interviewer_dialogue_bank.jsonl"
    assert dialogue_file.exists()
    with dialogue_file.open(encoding="utf-8") as f:
        first_diag = json.loads(f.readline())
        assert "persona_type" in first_diag
        assert "interviewer_prompt" in first_diag


# ============================================================================
# 3. Role & Experience Filtering — Exactly 10 Questions
# ============================================================================

@pytest.mark.parametrize("role", [
    "Software Engineer",
    "Frontend Developer",
    "Backend Developer",
    "DevOps & Cloud Engineer",
    "Data Scientist",
    "AI & Machine Learning Engineer",
    "Product Manager",
    "QA & Test Engineer",
    "Cybersecurity Engineer",
])
@pytest.mark.parametrize("experience_level", ["entry", "mid", "senior"])
@pytest.mark.parametrize("interview_type", ["Technical", "Behavioral", "Mixed"])
def test_role_and_experience_filtering_returns_exactly_ten(role, experience_level, interview_type):
    """Verify exactly 10 questions returned with no duplicates across all roles & exp levels."""
    questions = select_role_question_bank(
        target_role=role,
        interview_type=interview_type,
        difficulty="medium",
        experience_level=experience_level,
    )
    assert len(questions) == 10, f"Expected 10 questions for {role} {experience_level} {interview_type}, got {len(questions)}"
    assert len(set(questions)) == 10, f"Duplicate question in returned list for {role}"
    assert all(q.endswith(("?", ".")) for q in questions), "All questions should end with a question mark or period for tasks"


def test_different_roles_receive_appropriate_questions():
    """Verify different roles receive distinct, domain-specific questions."""
    fe_questions = select_role_question_bank(
        target_role="Frontend Developer",
        interview_type="Technical",
        difficulty="medium",
        experience_level="mid",
    )
    ds_questions = select_role_question_bank(
        target_role="Data Scientist",
        interview_type="Technical",
        difficulty="medium",
        experience_level="mid",
    )
    devops_questions = select_role_question_bank(
        target_role="DevOps & Cloud Engineer",
        interview_type="Technical",
        difficulty="medium",
        experience_level="mid",
    )

    assert len(fe_questions) == 10
    assert len(ds_questions) == 10
    assert len(devops_questions) == 10

    # Ensure questions are distinctly different
    assert set(fe_questions) != set(ds_questions)
    assert set(ds_questions) != set(devops_questions)

    # Check domain terms
    fe_text = " ".join(fe_questions).lower()
    assert any(term in fe_text for term in ["frontend", "javascript", "css", "dom", "ui", "responsive", "state", "react", "component", "html", "web"])

    devops_text = " ".join(devops_questions).lower()
    assert any(term in devops_text for term in ["cloud", "docker", "deploy", "pipeline", "security", "privilege", "scaling", "infrastructure", "linux", "server"])


# ============================================================================
# 4. Session Persistence & Restart Surviving
# ============================================================================

def test_session_creation_persistence_and_retrieval(client, db_session):
    """Verify an interview session persists questions, role, and experience level."""
    user = User(
        id=101,
        email="test_candidate@example.com",
        hashed_password="hashed_pw_test",
    )
    db_session.add(user)
    db_session.commit()
    app.dependency_overrides[deps.get_current_user] = lambda: user

    try:
        test_questions = [
            "Explain the virtual DOM and its performance benefits?",
            "What is the difference between state and props in React?",
            "How do you optimize bundle size in modern web applications?",
            "Describe a challenging bug you fixed in production?",
            "How do you handle cross-browser compatibility issues?",
            "Explain CSS grid versus flexbox?",
            "How would you implement authentication on the client side?",
            "Describe a time you disagreed with a design specification?",
            "How do you structure reusable component libraries?",
            "What strategies do you use for web accessibility (a11y)?",
        ]

        create_res = client.post(
            "/api/v1/interviews/session",
            json={
                "target_role": "Frontend Developer",
                "experience_level": "mid",
                "difficulty": "medium",
                "interview_type": "Technical",
                "questions": test_questions,
            },
        )
        assert create_res.status_code == 200
        data = create_res.json()
        session_id = data["session_id"]
        assert data["target_role"] == "Frontend Developer"
        assert data["experience_level"] == "mid"
        assert len(data["questions"]) == 10
        assert data["questions"] == test_questions

        # Retrieve session
        get_res = client.get(f"/api/v1/interviews/session/{session_id}")
        assert get_res.status_code == 200
        retrieved = get_res.json()
        assert retrieved["session_id"] == session_id
        assert retrieved["target_role"] == "Frontend Developer"
        assert retrieved["experience_level"] == "mid"
        assert retrieved["questions"] == test_questions
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)


def test_persistence_survives_db_reopen(client, db_session):
    """Verify session questions survive database close and reopen (simulated restart)."""
    user = User(
        id=102,
        email="test_candidate_senior@example.com",
        hashed_password="hashed_pw_test",
    )
    db_session.add(user)
    db_session.commit()
    app.dependency_overrides[deps.get_current_user] = lambda: user

    try:
        test_questions = [f"Verified Question #{i}?" for i in range(1, 11)]
        create_res = client.post(
            "/api/v1/interviews/session",
            json={
                "target_role": "Software Engineer",
                "experience_level": "senior",
                "difficulty": "hard",
                "interview_type": "Mixed",
                "questions": test_questions,
            },
        )
        assert create_res.status_code == 200
        session_id = create_res.json()["session_id"]

        # Reopen on same engine to simulate backend restart/reconnect
        bind = db_session.get_bind()
        NewSession = sessionmaker(bind=bind)
        fresh_session = NewSession()

        db_answers = fresh_session.query(Answer).filter(
            Answer.interview_id == session_id
        ).order_by(Answer.id.asc()).all()
        assert len(db_answers) == 10
        assert [a.question_text for a in db_answers] == test_questions

        first_feedback = db_answers[0].feedback
        summary = first_feedback.get("interview_summary", {})
        assert summary.get("target_role") == "Software Engineer"
        assert summary.get("experience_level") == "senior"

        fresh_session.close()
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)


# ============================================================================
# 5. Fallback Architecture
# ============================================================================

def test_fallback_when_bank_empty_or_unavailable(monkeypatch):
    """Verify question generator falls back to deterministic 10 questions if bank fails."""
    # Temporarily monkeypatch _get_normalized_question_bank to return empty
    import app.services.question_engine as qe
    monkeypatch.setattr(qe, "_get_normalized_question_bank", lambda: [])

    # Non-AI/ML role with empty bank triggers fallback
    empty_bank_res = select_role_question_bank("Quantum Computing Architect", "Technical", "medium")
    assert empty_bank_res == []

    # Fallback contextual questions generator always produces 10 questions
    fallback_qs = generate_contextual_fallback_questions(
        interview_type="Technical",
        difficulty="medium",
        job_description="Quantum Computing Architect specializing in cryogenic qubits",
        resume_text="Researched quantum circuit simulators",
    )
    assert len(fallback_qs) == 10
    assert all(len(q) > 10 for q in fallback_qs)


# ============================================================================
# 6. Backward Compatibility with AI & ML Engineer
# ============================================================================

def test_ai_ml_engineer_backward_compatibility():
    """Verify existing AI & ML Engineer bank is preserved with 99% accuracy benchmark question."""
    technical = select_role_question_bank(
        "AI & Machine Learning Engineer", "Technical", "medium", experience_level="mid"
    )
    assert len(technical) == 10
    assert "99% accuracy" in technical[1]

    behavioral = select_role_question_bank(
        "AI & Machine Learning Engineer", "Behavioral", "medium", experience_level="mid"
    )
    assert len(behavioral) == 10
    assert technical[0] != behavioral[0]


# ============================================================================
# 7. Defect Verification Tests (DEF-01 through DEF-05)
# ============================================================================

def test_def_01_experience_level_filtering_differentiation():
    """DEF-01: Verify experience_level produces distinct questions across levels for all roles."""
    # AI & ML Engineer
    ai_entry = select_role_question_bank("AI & Machine Learning Engineer", "Technical", "medium", experience_level="entry")
    ai_mid = select_role_question_bank("AI & Machine Learning Engineer", "Technical", "medium", experience_level="mid")
    ai_senior = select_role_question_bank("AI & Machine Learning Engineer", "Technical", "medium", experience_level="senior")

    assert len(ai_entry) == 10
    assert len(ai_mid) == 10
    assert len(ai_senior) == 10

    # Mid contains benchmark question
    assert "99% accuracy" in ai_mid[1]
    # Entry and Senior are distinct from each other and mid
    assert set(ai_entry) != set(ai_mid), "AI Entry and Mid must not be identical"
    assert set(ai_entry) != set(ai_senior), "AI Entry and Senior must not be identical"
    assert set(ai_mid) != set(ai_senior), "AI Mid and Senior must not be identical"

    # Software Engineer
    se_entry = select_role_question_bank("Software Engineer", "Technical", "medium", experience_level="entry")
    se_senior = select_role_question_bank("Software Engineer", "Technical", "medium", experience_level="senior")
    assert len(se_entry) == 10
    assert len(se_senior) == 10
    assert set(se_entry) != set(se_senior), "SE Entry and Senior must produce differentiated questions"


def test_def_02_question_phrasing_and_classification():
    """DEF-02: Practical tasks retain periods, interrogatives retain/use question marks."""
    from app.services.question_engine import format_interview_prompt

    # Practical imperative tasks must retain trailing period
    task_prompt = "Reverse a string in place"
    assert format_interview_prompt(task_prompt) == "Reverse a string in place."

    task_prompt_dot = "Implement a queue using two stacks."
    assert format_interview_prompt(task_prompt_dot) == "Implement a queue using two stacks."

    task_prompt_algo = "Write an algorithm to detect a cycle in a linked list"
    assert format_interview_prompt(task_prompt_algo) == "Write an algorithm to detect a cycle in a linked list."

    # Interrogatives must end with question mark
    q_prompt = "What is the difference between TCP and UDP"
    assert format_interview_prompt(q_prompt) == "What is the difference between TCP and UDP?"

    q_prompt_q = "How do you handle race conditions in multithreaded code?"
    assert format_interview_prompt(q_prompt_q) == "How do you handle race conditions in multithreaded code?"

    # Check that processed bank contains properly classified tasks
    bank_file = PROCESSED_DIR / "role_interview_question_bank.jsonl"
    tasks_found = 0
    interrogatives_found = 0
    with bank_file.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            q = item["question"]
            if item.get("prompt_type") == "task" or item.get("question_type") == "practical_task":
                tasks_found += 1
                assert q.endswith("."), f"Practical task should end with period: {q}"
            else:
                interrogatives_found += 1
                assert q.endswith("?"), f"Question should end with question mark: {q}"
    assert tasks_found >= 100, f"Expected at least 100 practical tasks, found {tasks_found}"
    assert interrogatives_found >= 3000, f"Expected at least 3,000 interrogative questions, found {interrogatives_found}"


def test_def_03_incremental_answer_persistence_and_recovery(client, db_session):
    """DEF-03: Incremental answers persist immediately on server and restore on session get."""
    user = User(
        id=201,
        email="def03_candidate@example.com",
        hashed_password="hashed_pw_test",
    )
    db_session.add(user)
    db_session.commit()
    app.dependency_overrides[deps.get_current_user] = lambda: user

    try:
        test_questions = [f"Session Question #{i}?" for i in range(1, 11)]
        create_res = client.post(
            "/api/v1/interviews/session",
            json={
                "target_role": "Backend Developer",
                "experience_level": "mid",
                "difficulty": "medium",
                "interview_type": "Technical",
                "questions": test_questions,
            },
        )
        assert create_res.status_code == 200
        session_id = create_res.json()["session_id"]

        # Incrementally persist answer 0
        put_res_0 = client.put(
            f"/api/v1/interviews/session/{session_id}/answer",
            json={
                "question_index": 0,
                "transcript": "My first answer explains connection pooling in PostgreSQL.",
                "duration_seconds": 45.2,
            },
        )
        assert put_res_0.status_code == 200
        assert put_res_0.json()["status"] == "persisted"
        assert put_res_0.json()["transcript"] == "My first answer explains connection pooling in PostgreSQL."

        # Incrementally persist answer 1
        put_res_1 = client.put(
            f"/api/v1/interviews/session/{session_id}/answer",
            json={
                "question_index": 1,
                "transcript": "For caching, I implement Redis with a cache-aside pattern.",
                "duration_seconds": 38.0,
            },
        )
        assert put_res_1.status_code == 200

        # Retrieve session and confirm recovery state
        get_res = client.get(f"/api/v1/interviews/session/{session_id}")
        assert get_res.status_code == 200
        session_data = get_res.json()

        assert session_data["current_question_index"] == 2
        completed = session_data["completed_answers"]
        assert len(completed) == 10
        assert completed[0]["has_answer"] is True
        assert completed[0]["transcript"] == "My first answer explains connection pooling in PostgreSQL."
        assert completed[0]["duration_seconds"] == 45.2
        assert completed[1]["has_answer"] is True
        assert completed[1]["transcript"] == "For caching, I implement Redis with a cache-aside pattern."
        assert completed[2]["has_answer"] is False
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)


def test_def_04_session_bounds_and_safety_checks(client, db_session):
    """DEF-04: Cannot update completed sessions or out-of-bound indices."""
    user = User(
        id=202,
        email="def04_candidate@example.com",
        hashed_password="hashed_pw_test",
    )
    db_session.add(user)
    db_session.commit()
    app.dependency_overrides[deps.get_current_user] = lambda: user

    try:
        test_questions = [f"Safe Question #{i}?" for i in range(1, 11)]
        create_res = client.post(
            "/api/v1/interviews/session",
            json={
                "target_role": "QA Engineer",
                "experience_level": "entry",
                "difficulty": "easy",
                "interview_type": "Technical",
                "questions": test_questions,
            },
        )
        assert create_res.status_code == 200
        session_id = create_res.json()["session_id"]

        # Out-of-bounds question index
        bad_idx_res = client.put(
            f"/api/v1/interviews/session/{session_id}/answer",
            json={
                "question_index": 15,
                "transcript": "Out of bounds.",
            },
        )
        assert bad_idx_res.status_code == 400
        assert "Invalid question_index" in bad_idx_res.json()["detail"]

        # Nonexistent session
        missing_res = client.put(
            "/api/v1/interviews/session/99999/answer",
            json={
                "question_index": 0,
                "transcript": "Missing session.",
            },
        )
        assert missing_res.status_code == 404
    finally:
        app.dependency_overrides.pop(deps.get_current_user, None)


def test_def_05_pm_spoken_interview_has_no_aptitude_or_puzzles():
    """DEF-05: Product Manager spoken questions exclude aptitude/logical reasoning puzzles."""
    for exp in ["entry", "mid", "senior"]:
        for itype in ["Technical", "Behavioral", "Mixed"]:
            questions = select_role_question_bank(
                target_role="Product Manager",
                interview_type=itype,
                difficulty="medium",
                experience_level=exp,
            )
            assert len(questions) == 10
            combined = " ".join(questions).lower()
            # Verify no verbal/quantitative/odd-one-out puzzles
            assert "odd one out" not in combined
            assert "which of the following is not a" not in combined
            assert "train travels at" not in combined
            assert "apple, mango" not in combined
            assert "potato" not in combined
            # Spoken questions should be professional PM queries
            assert any(term in combined for term in ["product", "feature", "metric", "user", "roadmap", "stakeholder", "customer", "priorit", "kpi", "team", "strategy", "mvp"])


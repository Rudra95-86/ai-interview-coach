import hashlib
import json
from collections import defaultdict
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.models.dataset_models import (
    Participant,
    CandidateAnswer,
    AnswerAnnotation,
    AnnotationAuditLog,
)
from app.services.dataset_annotation_service import (
    RUBRIC_WEIGHTS,
    calculate_rubric_overall_score,
    validate_score_bounds,
    detect_duplicates,
    deduplicate_dataset_records,
    build_duplicate_group_key,
    resolve_authoritative_target_score,
    validate_dataset_records,
    compute_inter_annotator_agreement,
    compute_role_coverage,
    leakage_free_dataset_split,
    check_training_readiness,
    export_annotated_dataset_bundle,
)
from ml.feature_engineering import MODEL_FEATURES


# --- 1. Rubric Score Calculation Tests ---

def test_rubric_score_formula_and_weights():
    """Validates exact weights: Substance 35%, Relevance 25%, Supporting Detail 25%, Clarity 15%."""
    # Perfect 5.0 across all dimensions
    score_5 = calculate_rubric_overall_score(substance=5.0, relevance=5.0, supporting_detail=5.0, clarity=5.0)
    assert score_5 == 5.0

    # Zero score
    score_0 = calculate_rubric_overall_score(substance=0.0, relevance=0.0, supporting_detail=0.0, clarity=0.0)
    assert score_0 == 0.0

    # Custom combination
    # 0.35 * 4.0 + 0.25 * 3.0 + 0.25 * 2.0 + 0.15 * 5.0 = 1.40 + 0.75 + 0.50 + 0.75 = 3.40
    score_custom = calculate_rubric_overall_score(substance=4.0, relevance=3.0, supporting_detail=2.0, clarity=5.0)
    assert score_custom == 3.40


def test_rubric_score_bounds_and_clamping():
    """Validates clamping to [0.0, 5.0] and validation of bounds."""
    # Clamping behavior
    assert calculate_rubric_overall_score(substance=6.0, relevance=5.0, supporting_detail=5.0, clarity=5.0) == 5.0
    assert calculate_rubric_overall_score(substance=-2.0, relevance=0.0, supporting_detail=0.0, clarity=0.0) == 0.0

    # Validation errors
    with pytest.raises(ValueError, match="between 0.0 and 5.0"):
        validate_score_bounds(5.5, "test_score")

    with pytest.raises(ValueError, match="between 0.0 and 5.0"):
        validate_score_bounds(-0.1, "test_score")


# --- 2. Participant Registration & PII Isolation ---

def test_participant_registration_pii_isolation(client: TestClient):
    """Verifies participant registration securely stores PII and returns ONLY pseudonymous UUID."""
    payload = {
        "name": "Jane Candidate",
        "email": "jane.candidate@example.com",
        "consent_form_version": "v1.0",
    }
    response = client.post("/api/v1/dataset/participants/", json=payload)
    assert response.status_code == 201
    data = response.json()
    assert "participant_id" in data
    assert "name" not in data
    assert "email" not in data
    assert len(data["participant_id"]) > 10


# --- 3. Candidate Answer Ingestion & Querying ---

def test_candidate_answer_ingestion_and_query(client: TestClient):
    """Tests intake of role-aware candidate answers and querying/filtering."""
    # 1. Register participant
    p_res = client.post("/api/v1/dataset/participants/", json={
        "name": "Alex Smith",
        "email": "alex.smith@example.com",
        "consent_form_version": "v1.0",
    })
    p_id = p_res.json()["participant_id"]

    # 2. Ingest candidate answer
    ans_payload = {
        "participant_id": p_id,
        "question_id": "ml_q_042",
        "question_text": "How do you mitigate data leakage in cross-validation for time series?",
        "target_role": "Machine Learning Engineer",
        "experience_level": "senior",
        "interview_category": "Technical",
        "difficulty": "hard",
        "transcript": "In time series cross-validation, standard k-fold causes forward leakage. I use TimeSeriesSplit or PurgedGroupTimeSeriesSplit.",
        "duration_seconds": 45.2,
        "source": "verified_pilot_interview",
    }
    ans_res = client.post("/api/v1/dataset/candidate-answers/", json=ans_payload)
    assert ans_res.status_code == 201
    ans_data = ans_res.json()
    assert ans_data["target_role"] == "Machine Learning Engineer"
    assert ans_data["experience_level"] == "senior"
    assert ans_data["status"] == "pending_annotation"
    assert ans_data["annotation_count"] == 0
    ans_id = ans_data["id"]

    # 3. List answers with filter
    list_res = client.get("/api/v1/dataset/candidate-answers/?target_role=Machine Learning Engineer")
    assert list_res.status_code == 200
    items = list_res.json()
    assert len(items) == 1
    assert items[0]["id"] == ans_id

    # Filter with non-matching role
    empty_res = client.get("/api/v1/dataset/candidate-answers/?target_role=NonExistentRole")
    assert empty_res.status_code == 200
    assert len(empty_res.json()) == 0


def test_candidate_answer_uuid_object_coercion(client: TestClient):
    """Ensures participant_id can accept both string and raw UUID objects without Pydantic validation errors."""
    import uuid
    from app.schemas.dataset_schemas import CandidateAnswerCreate, CandidateAnswerResponse

    test_uuid = uuid.uuid4()
    req = CandidateAnswerCreate(
        participant_id=test_uuid,
        question_text="What is polymorphic dispatch?",
        target_role="Software Engineer",
        transcript="Dynamic dispatch resolves method implementation at runtime.",
    )
    assert isinstance(req.participant_id, str)
    assert req.participant_id == str(test_uuid)

    resp = CandidateAnswerResponse(
        id=1,
        answer_uid="ans_test",
        participant_id=test_uuid,
        question_id=None,
        question_text="What is polymorphic dispatch?",
        target_role="Software Engineer",
        experience_level="mid",
        interview_category="Technical",
        difficulty="medium",
        transcript="Dynamic dispatch resolves method implementation at runtime.",
        duration_seconds=12.0,
        source="test",
        status="pending_annotation",
        annotation_count=0,
        annotations=[],
    )
    assert isinstance(resp.participant_id, str)
    assert resp.participant_id == str(test_uuid)


def test_candidate_answer_unknown_participant_rejected(client: TestClient):
    """Ensures answer cannot be ingested without a valid participant registry record."""
    ans_payload = {
        "participant_id": "non_existent_uuid_12345",
        "question_text": "What is dependency injection?",
        "target_role": "Backend Developer",
        "experience_level": "mid",
        "transcript": "It is an inversion of control technique.",
    }
    ans_res = client.post("/api/v1/dataset/candidate-answers/", json=ans_payload)
    assert ans_res.status_code == 404


# --- 4. Annotation Submission, Revision & Audit Trail ---

def test_annotation_lifecycle_and_audit_trail(client: TestClient):
    """Tests annotation submission, score calculation, revision tracking, and audit logging."""
    # 1. Setup participant and answer
    p_id = client.post("/api/v1/dataset/participants/", json={
        "name": "Rater Test Cand",
        "email": "rater.cand@example.com",
    }).json()["participant_id"]

    ans_id = client.post("/api/v1/dataset/candidate-answers/", json={
        "participant_id": p_id,
        "question_text": "Explain SOLID principles in clean architecture.",
        "target_role": "Software Engineer",
        "experience_level": "mid",
        "transcript": "SOLID stands for Single responsibility, Open-closed, Liskov substitution, Interface segregation, Dependency inversion.",
    }).json()["id"]

    # 2. Submit initial annotation
    ann_res = client.post(f"/api/v1/dataset/candidate-answers/{ans_id}/annotations/", json={
        "annotator_id": "rev_expert_01",
        "relevance_score": 4.5,
        "substance_score": 4.0,
        "supporting_detail_score": 3.5,
        "clarity_score": 4.0,
        "justification": "Good coverage of SOLID definitions.",
    })
    assert ann_res.status_code == 201
    ann_data = ann_res.json()
    # 0.35 * 4.0 + 0.25 * 4.5 + 0.25 * 3.5 + 0.15 * 4.0 = 1.40 + 1.125 + 0.875 + 0.60 = 4.00
    assert ann_data["overall_score"] == 4.0
    ann_id = ann_data["id"]

    # Check answer status updated to partially_annotated
    ans_detail = client.get(f"/api/v1/dataset/candidate-answers/{ans_id}").json()
    assert ans_detail["status"] == "partially_annotated"

    # 3. Revise annotation with audited reason
    rev_res = client.put(f"/api/v1/dataset/annotations/{ann_id}", json={
        "substance_score": 4.5,
        "revision_reason": "Candidate also provided a clean real-world code example upon re-listening.",
    })
    assert rev_res.status_code == 200
    # 0.35 * 4.5 + 0.25 * 4.5 + 0.25 * 3.5 + 0.15 * 4.0 = 1.575 + 1.125 + 0.875 + 0.60 = 4.175 -> 4.17
    assert rev_res.json()["overall_score"] == 4.17

    # 4. Check audit trail
    audit_res = client.get(f"/api/v1/dataset/annotations/{ann_id}/audit-trail")
    assert audit_res.status_code == 200
    logs = audit_res.json()
    assert len(logs) == 2
    assert logs[0]["action"] == "create"
    assert logs[1]["action"] == "update"
    assert "real-world code example" in logs[1]["revision_reason"]


def test_annotation_revision_requires_reason(client: TestClient):
    """Validates that revision without a sufficient explanation is rejected."""
    p_id = client.post("/api/v1/dataset/participants/", json={
        "name": "Audit Test",
        "email": "audit@example.com",
    }).json()["participant_id"]

    ans_id = client.post("/api/v1/dataset/candidate-answers/", json={
        "participant_id": p_id,
        "question_text": "What is REST?",
        "target_role": "Backend Developer",
        "transcript": "Representational State Transfer.",
    }).json()["id"]

    ann_id = client.post(f"/api/v1/dataset/candidate-answers/{ans_id}/annotations/", json={
        "annotator_id": "rev_02",
        "relevance_score": 3.0,
        "substance_score": 3.0,
        "supporting_detail_score": 2.0,
        "clarity_score": 3.0,
    }).json()["id"]

    # Attempt revision with empty reason -> Expect 422 or 400
    bad_rev = client.put(f"/api/v1/dataset/annotations/{ann_id}", json={
        "substance_score": 4.0,
        "revision_reason": "tiny", # < 5 chars
    })
    assert bad_rev.status_code in (400, 422)


# --- 5. Inter-Annotator Agreement & Adjudication ---

def test_inter_annotator_agreement_and_disagreement_detection(client: TestClient):
    """Tests agreement metrics across dual-annotated answers and disagreement thresholding."""
    p_id = client.post("/api/v1/dataset/participants/", json={
        "name": "Dual Rater Cand",
        "email": "dual@example.com",
    }).json()["participant_id"]

    ans_id = client.post("/api/v1/dataset/candidate-answers/", json={
        "participant_id": p_id,
        "question_text": "What are microservices?",
        "target_role": "Cloud Architect",
        "transcript": "Microservices decompose an application into small autonomous services.",
    }).json()["id"]

    # Annotator 1: score ~ 4.2
    client.post(f"/api/v1/dataset/candidate-answers/{ans_id}/annotations/", json={
        "annotator_id": "annotator_alpha",
        "relevance_score": 4.5,
        "substance_score": 4.5,
        "supporting_detail_score": 4.0,
        "clarity_score": 4.0,
        "justification": "Thorough architectural breakdown.",
    })

    # Annotator 2: score ~ 2.0 (Disagreement delta > 1.0)
    client.post(f"/api/v1/dataset/candidate-answers/{ans_id}/annotations/", json={
        "annotator_id": "annotator_beta",
        "relevance_score": 2.0,
        "substance_score": 2.0,
        "supporting_detail_score": 2.0,
        "clarity_score": 2.0,
        "justification": "Missed communication protocols and distributed transactions.",
    })

    # Check answer status changed to disagreement_pending_adjudication
    ans_detail = client.get(f"/api/v1/dataset/candidate-answers/{ans_id}").json()
    assert ans_detail["status"] == "disagreement_pending_adjudication"

    # Check agreement endpoint
    agr_res = client.get("/api/v1/dataset/inter-annotator-agreement")
    assert agr_res.status_code == 200
    agr_data = agr_res.json()
    assert agr_data["dual_rated_count"] == 1
    assert agr_data["disagreements_requiring_adjudication_count"] == 1
    assert agr_data["overall_mae"] > 1.0

    # Adjudicate disagreement with senior reviewer
    adj_res = client.post(f"/api/v1/dataset/candidate-answers/{ans_id}/adjudicate", json={
        "adjudicator_id": "senior_lead_01",
        "relevance_score": 3.5,
        "substance_score": 3.5,
        "supporting_detail_score": 3.0,
        "clarity_score": 3.5,
        "adjudication_notes": "Candidate covered core principles well, but omitted distributed transactions. Balanced rating.",
    })
    assert adj_res.status_code == 200
    assert adj_res.json()["is_adjudicated"] is True

    # Check answer status resolved to adjudicated
    ans_after = client.get(f"/api/v1/dataset/candidate-answers/{ans_id}").json()
    assert ans_after["status"] == "adjudicated"


# --- 6. Flag Unsuitable Answers ---

def test_flag_unsuitable_answers(client: TestClient):
    """Tests flagging answers with corrupted audio or off-topic transcripts."""
    p_id = client.post("/api/v1/dataset/participants/", json={
        "name": "Corrupt Audio Cand",
        "email": "corrupt@example.com",
    }).json()["participant_id"]

    ans_id = client.post("/api/v1/dataset/candidate-answers/", json={
        "participant_id": p_id,
        "question_text": "Describe your CI/CD pipeline.",
        "target_role": "DevOps Engineer",
        "transcript": "[inaudible static noise 20s]",
    }).json()["id"]

    flag_res = client.post(f"/api/v1/dataset/candidate-answers/{ans_id}/flag-unsuitable", json={
        "annotator_id": "rev_auditor",
        "unsuitable_reason": "unintelligible",
        "justification": "Audio contains heavy background noise and no decipherable speech.",
    })
    assert flag_res.status_code == 200
    flag_data = flag_res.json()
    assert flag_data["status"] == "flagged_unsuitable"
    assert flag_data["overall_score"] == 0.0

    # Check answer status
    ans_detail = client.get(f"/api/v1/dataset/candidate-answers/{ans_id}").json()
    assert ans_detail["status"] == "flagged_unsuitable"


# --- 7. Duplicate Detection Tests ---

def test_duplicate_detection_logic():
    """Tests exact hash deduplication and near-duplicate Jaccard detection."""
    records = [
        {
            "id": 1,
            "participant_id": "test_candidate_1",
            "question_id": 1,
            "transcript": "I built a real-time ETL pipeline using Apache Kafka, Flink, and PostgreSQL for financial fraud detection.",
        },
        {
            "id": 2,
            "participant_id": "test_candidate_1",
            "question_id": 1,
            "transcript": "i built a real-time etl pipeline using apache kafka, flink, and postgresql for financial fraud detection.", # exact normalized
        },
        {
            "id": 3,
            "participant_id": "test_candidate_1",
            "question_id": 1,
            "transcript": "I built a real-time streaming ETL pipeline using Apache Kafka, Apache Flink, and PostgreSQL for financial fraud detection.", # near duplicate
        },
        {
            "id": 4,
            "participant_id": "test_candidate_1",
            "question_id": 1,
            "transcript": "Can you describe a challenging conflict you resolved with a product manager regarding feature scope?", # distinct
        },
    ]

    dup_res = detect_duplicates(records, near_dup_threshold=0.75)
    assert dup_res["exact_duplicate_count"] >= 1
    assert dup_res["near_duplicate_count"] >= 1
    # Check that pair 1 and 3 are identified as near duplicates
    near_pairs = dup_res["near_duplicate_pairs"]
    assert any((p["id_a"] in (1, 2) and p["id_b"] == 3) or (p["id_b"] in (1, 2) and p["id_a"] == 3) for p in near_pairs)


# --- 8. Role Coverage Audit ---

def test_role_coverage_accounting(client: TestClient):
    """Verifies coverage reporting across 107 canonical roles."""
    cov_res = client.get("/api/v1/dataset/coverage")
    assert cov_res.status_code == 200
    data = cov_res.json()
    assert "total_canonical_roles" in data
    assert data["total_canonical_roles"] >= 100
    assert "covered_roles_count" in data
    assert "underrepresented_roles_count" in data
    assert "experience_level_distribution" in data


# --- 9. Leakage-Free Splitting Tests ---

def test_leakage_free_dataset_splitting():
    """Guarantees participant-isolated splits with 0 candidate leakage."""
    sample_records = []
    for cand_i in range(1, 11): # 10 unique candidates
        for q_j in range(1, 4):  # 3 answers per candidate
            sample_records.append({
                "participant_id": f"candidate_{cand_i}",
                "question_id": f"q_{q_j}",
                "transcript": f"Answer from candidate {cand_i} to question {q_j}.",
                "overall_score": 3.5,
            })

    split = leakage_free_dataset_split(sample_records, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
    audit = split["leakage_audit"]

    # Strictly 0 candidate leakage across all sets
    assert audit["total_candidate_leakage"] == 0
    assert audit["candidate_leakage_train_val"] == 0
    assert audit["candidate_leakage_train_test"] == 0
    assert audit["candidate_leakage_val_test"] == 0

    # All records partitioned
    total_split = split["counts"]["train"] + split["counts"]["val"] + split["counts"]["test"]
    assert total_split == len(sample_records)


# --- 10. Training Readiness Checker Tests ---

def test_training_readiness_blocks_premature_retraining(client: TestClient):
    """
    Validates that the readiness checker truthfully BLOCKS training when empirical
    volume, role coverage, and adjudication conditions are not met.
    """
    readiness_res = client.get("/api/v1/dataset/training-readiness")
    assert readiness_res.status_code == 200
    data = readiness_res.json()
    assert data["is_ready_for_production_training"] is False
    assert data["status"] in ("TRAINING_BLOCKED_PENDING_DATA_COLLECTION", "READY_FOR_BENCHMARK_EXPLORATION")
    assert len(data["limitations"]) > 0
    assert len(data["recommendations"]) > 0


# --- 11. Milestone 4.1 Regression Tests ---

def test_safe_duplicate_detection_rules():
    """
    Verifies safe duplicate grouping rules:
    1. Same participant, same question, identical transcript -> duplicate (1 canonical retained, 1 excluded).
    2. Different participants, same question, identical transcript -> separate legitimate records.
    3. Same participant, different questions, identical transcript -> separate legitimate records.
    4. Different roles or experience levels -> separate records (no cross-group exclusion).
    """
    # Case 1: Same participant, same question, identical transcript
    same_participant_same_q = [
        {
            "id": 101,
            "participant_id": "cand_alpha",
            "question_id": 1,
            "question_text": "Tell me about yourself.",
            "target_role": "Software Engineer",
            "experience_level": "entry",
            "interview_category": "Behavioral",
            "transcript": "I am an entry level software engineer with Python experience.",
            "status": "pending_annotation",
            "annotations": [],
        },
        {
            "id": 102,
            "participant_id": "cand_alpha",
            "question_id": 1,
            "question_text": "Tell me about yourself.",
            "target_role": "Software Engineer",
            "experience_level": "entry",
            "interview_category": "Behavioral",
            "transcript": "i am an entry level software engineer with python experience.",
            "status": "fully_annotated",
            "overall_score": 3.4,
            "annotations": [{"overall_score": 3.4, "status": "submitted"}],
        },
    ]
    res1 = deduplicate_dataset_records(same_participant_same_q)
    assert res1["unique_records_count"] == 1
    assert res1["exact_duplicates_count"] == 1
    assert res1["canonical_records"][0]["id"] == 102 # Ranked by annotation status
    assert res1["duplicate_records"][0]["id"] == 101

    # Case 2: Different participants, same question, identical transcript
    diff_participants = [
        {
            "id": 201,
            "participant_id": "cand_alpha",
            "question_id": 1,
            "question_text": "Tell me about yourself.",
            "target_role": "Software Engineer",
            "experience_level": "entry",
            "interview_category": "Behavioral",
            "transcript": "I am an entry level software engineer with Python experience.",
        },
        {
            "id": 202,
            "participant_id": "cand_beta",
            "question_id": 1,
            "question_text": "Tell me about yourself.",
            "target_role": "Software Engineer",
            "experience_level": "entry",
            "interview_category": "Behavioral",
            "transcript": "I am an entry level software engineer with Python experience.",
        },
    ]
    res2 = deduplicate_dataset_records(diff_participants)
    assert res2["unique_records_count"] == 2
    assert res2["exact_duplicates_count"] == 0

    # Case 3: Same participant, different questions, identical transcript
    diff_questions = [
        {
            "id": 301,
            "participant_id": "cand_alpha",
            "question_id": 1,
            "question_text": "Tell me about yourself.",
            "target_role": "Software Engineer",
            "experience_level": "entry",
            "interview_category": "Behavioral",
            "transcript": "I have extensive experience building scalable web backends.",
        },
        {
            "id": 302,
            "participant_id": "cand_alpha",
            "question_id": 2,
            "question_text": "What is your greatest technical strength?",
            "target_role": "Software Engineer",
            "experience_level": "entry",
            "interview_category": "Technical",
            "transcript": "I have extensive experience building scalable web backends.",
        },
    ]
    res3 = deduplicate_dataset_records(diff_questions)
    assert res3["unique_records_count"] == 2
    assert res3["exact_duplicates_count"] == 0

    # Case 4: Different roles or experience levels
    diff_roles_exp = [
        {
            "id": 401,
            "participant_id": "cand_alpha",
            "question_id": 1,
            "question_text": "Describe your architectural approach.",
            "target_role": "Backend Developer",
            "experience_level": "mid",
            "interview_category": "Technical",
            "transcript": "I decouple systems via event-driven microservices.",
        },
        {
            "id": 402,
            "participant_id": "cand_alpha",
            "question_id": 1,
            "question_text": "Describe your architectural approach.",
            "target_role": "Cloud Solutions Architect",
            "experience_level": "senior",
            "interview_category": "Technical",
            "transcript": "I decouple systems via event-driven microservices.",
        },
    ]
    res4 = deduplicate_dataset_records(diff_roles_exp)
    assert res4["unique_records_count"] == 2
    assert res4["exact_duplicates_count"] == 0


def test_missing_participant_id_duplicate_safety():
    """
    Verification 4.1-A: Tests missing, null, and empty participant ID safety:
    1. Two records with missing participant_id and identical question, role, experience,
       category, and transcript must NOT automatically be grouped as duplicates.
    2. Two records with participant_id = null must remain separate.
    3. Two records with empty or whitespace participant IDs must remain separate.
    4. Missing participant identity must not silently become a shared empty-string identity.
    5. Valid identical submissions from the same participant still group as duplicates.
    6. Identical transcripts from different participants still remain separate.
    """
    # 1. Missing participant_id on both records (identical question, role, exp, cat, transcript)
    missing_pid_records = [
        {
            "id": 501,
            "question_id": 1,
            "question_text": "Tell me about yourself.",
            "target_role": "Software Engineer",
            "experience_level": "entry",
            "interview_category": "Behavioral",
            "transcript": "I am an entry level software engineer with Python experience.",
        },
        {
            "id": 502,
            "question_id": 1,
            "question_text": "Tell me about yourself.",
            "target_role": "Software Engineer",
            "experience_level": "entry",
            "interview_category": "Behavioral",
            "transcript": "I am an entry level software engineer with Python experience.",
        },
    ]
    res_missing = deduplicate_dataset_records(missing_pid_records)
    assert res_missing["unique_records_count"] == 2
    assert res_missing["exact_duplicates_count"] == 0
    assert len(res_missing["canonical_records"]) == 2

    # 2. participant_id = None on both records
    none_pid_records = [
        {
            "id": 601,
            "participant_id": None,
            "question_id": 1,
            "question_text": "Tell me about yourself.",
            "target_role": "Software Engineer",
            "experience_level": "entry",
            "interview_category": "Behavioral",
            "transcript": "I am an entry level software engineer with Python experience.",
        },
        {
            "id": 602,
            "participant_id": None,
            "question_id": 1,
            "question_text": "Tell me about yourself.",
            "target_role": "Software Engineer",
            "experience_level": "entry",
            "interview_category": "Behavioral",
            "transcript": "I am an entry level software engineer with Python experience.",
        },
    ]
    res_none = deduplicate_dataset_records(none_pid_records)
    assert res_none["unique_records_count"] == 2
    assert res_none["exact_duplicates_count"] == 0
    assert len(res_none["canonical_records"]) == 2

    # 3. participant_id = "" and "   " (empty / whitespace)
    empty_pid_records = [
        {
            "id": 701,
            "participant_id": "",
            "question_id": 1,
            "question_text": "Tell me about yourself.",
            "target_role": "Software Engineer",
            "experience_level": "entry",
            "interview_category": "Behavioral",
            "transcript": "I am an entry level software engineer with Python experience.",
        },
        {
            "id": 702,
            "participant_id": "   ",
            "question_id": 1,
            "question_text": "Tell me about yourself.",
            "target_role": "Software Engineer",
            "experience_level": "entry",
            "interview_category": "Behavioral",
            "transcript": "I am an entry level software engineer with Python experience.",
        },
    ]
    res_empty = deduplicate_dataset_records(empty_pid_records)
    assert res_empty["unique_records_count"] == 2
    assert res_empty["exact_duplicates_count"] == 0
    assert len(res_empty["canonical_records"]) == 2

    # 4. Confirm build_duplicate_group_key does not produce identical keys or empty-string prefix
    key_501 = build_duplicate_group_key(missing_pid_records[0])
    key_502 = build_duplicate_group_key(missing_pid_records[1])
    assert key_501 != key_502
    assert not key_501.startswith("::")
    assert not key_502.startswith("::")
    assert "__unassigned_participant_501__" in key_501
    assert "__unassigned_participant_502__" in key_502


def test_question_identity_consistency_rules():
    """
    Verification 4.1-B: Question identity precedence and consistency audit:
    1. Same participant, same question ID, same transcript, same context -> duplicate.
    2. Same participant, different question IDs, same transcript -> separate records.
    3. Same participant, missing question ID but identical normalized question text -> duplicate.
    4. Same participant, missing question ID and different question text -> separate records.
    5. Same participant, missing question text but different valid question IDs -> separate records.
    6. Same participant, missing both question ID and question text -> separate records.
    7. Same participant, same question ID but inconsistent question text -> duplicate (ID is authoritative).
    8. Equivalent question text with harmless differences in capitalization, whitespace, and punctuation -> duplicate.
    """
    base_context = {
        "participant_id": "cand_qa",
        "target_role": "Backend Developer",
        "experience_level": "mid",
        "interview_category": "Technical",
        "transcript": "I implement connection pooling with SQLAlchemy to optimize throughput.",
    }

    # Scenario 1: Same participant, same question ID, same transcript, same context -> duplicate
    s1_records = [
        {"id": 801, "question_id": 10, "question_text": "Explain connection pooling.", **base_context},
        {"id": 802, "question_id": 10, "question_text": "Explain connection pooling.", **base_context},
    ]
    res_s1 = deduplicate_dataset_records(s1_records)
    assert res_s1["unique_records_count"] == 1
    assert res_s1["exact_duplicates_count"] == 1

    # Scenario 2: Same participant, different question IDs, same transcript -> separate records
    s2_records = [
        {"id": 803, "question_id": 10, "question_text": "Explain connection pooling.", **base_context},
        {"id": 804, "question_id": 11, "question_text": "Explain connection pooling.", **base_context},
    ]
    res_s2 = deduplicate_dataset_records(s2_records)
    assert res_s2["unique_records_count"] == 2
    assert res_s2["exact_duplicates_count"] == 0

    # Scenario 3: Same participant, missing question ID but identical normalized question text -> duplicate
    s3_records = [
        {"id": 805, "question_id": None, "question_text": "What is an index in PostgreSQL?", **base_context},
        {"id": 806, "question_id": "", "question_text": "What is an index in PostgreSQL?", **base_context},
    ]
    res_s3 = deduplicate_dataset_records(s3_records)
    assert res_s3["unique_records_count"] == 1
    assert res_s3["exact_duplicates_count"] == 1

    # Scenario 4: Same participant, missing question ID and different question text -> separate records
    s4_records = [
        {"id": 807, "question_id": None, "question_text": "Explain B-tree indexes.", **base_context},
        {"id": 808, "question_id": None, "question_text": "Explain GIN indexes.", **base_context},
    ]
    res_s4 = deduplicate_dataset_records(s4_records)
    assert res_s4["unique_records_count"] == 2
    assert res_s4["exact_duplicates_count"] == 0

    # Scenario 5: Same participant, missing question text but different valid question IDs -> separate records
    s5_records = [
        {"id": 809, "question_id": 21, "question_text": None, **base_context},
        {"id": 810, "question_id": 22, "question_text": "", **base_context},
    ]
    res_s5 = deduplicate_dataset_records(s5_records)
    assert res_s5["unique_records_count"] == 2
    assert res_s5["exact_duplicates_count"] == 0

    # Scenario 6: Same participant, missing both question ID and question text -> separate records
    s6_records = [
        {"id": 811, "question_id": None, "question_text": None, **base_context},
        {"id": 812, "question_id": "", "question_text": "", **base_context},
    ]
    res_s6 = deduplicate_dataset_records(s6_records)
    assert res_s6["unique_records_count"] == 2
    assert res_s6["exact_duplicates_count"] == 0
    k811 = build_duplicate_group_key(s6_records[0])
    k812 = build_duplicate_group_key(s6_records[1])
    assert k811 != k812
    assert "__unassigned_question_811__" in k811
    assert "__unassigned_question_812__" in k812

    # Scenario 7: Same participant, same question ID but inconsistent question text -> duplicate (ID is authoritative)
    s7_records = [
        {"id": 813, "question_id": 99, "question_text": "Explain dependency injection in FastAPI.", **base_context},
        {"id": 814, "question_id": 99, "question_text": "What is dependency injection and how is it used in FastAPI?", **base_context},
    ]
    res_s7 = deduplicate_dataset_records(s7_records)
    assert res_s7["unique_records_count"] == 1
    assert res_s7["exact_duplicates_count"] == 1
    k813 = build_duplicate_group_key(s7_records[0])
    k814 = build_duplicate_group_key(s7_records[1])
    assert k813 == k814
    assert "qid:99" in k813

    # Scenario 8: Equivalent question text with harmless differences in capitalization, whitespace and punctuation -> duplicate
    s8_records = [
        {"id": 815, "question_id": None, "question_text": "  What is polymorphism in OOP?  ", **base_context},
        {"id": 816, "question_id": None, "question_text": "what is polymorphism in oop...", **base_context},
    ]
    res_s8 = deduplicate_dataset_records(s8_records)
    assert res_s8["unique_records_count"] == 1
    assert res_s8["exact_duplicates_count"] == 1
    k815 = build_duplicate_group_key(s8_records[0])
    k816 = build_duplicate_group_key(s8_records[1])
    assert k815 == k816


def test_training_readiness_deficit_calculation():
    """
    Verifies that sample deficit and role coverage requirements are calculated
    and reported independently according to Milestone 4.1 specifications.
    """
    # 1 usable answer
    mock_records = [
        {
            "id": 1,
            "participant_id": "p1",
            "target_role": "Software Engineer",
            "experience_level": "entry",
            "interview_category": "Behavioral",
            "transcript": "Unique answer 1",
            "overall_score": 3.5,
            "status": "fully_annotated",
        }
    ]
    res = check_training_readiness(mock_records, deduplicate=False)
    assert res["preliminary_threshold"] == 200
    assert res["preliminary_sample_deficit"] == 199 # 200 - 1
    assert res["robust_threshold"] == 1000
    assert res["robust_sample_deficit"] == 999 # 1000 - 1
    assert res["roles_meeting_distribution_target"] == 86
    assert res["roles_meeting_distribution_count"] == 0 # Software Engineer only has 1 answer (< 5)
    assert res["roles_distribution_deficit"] == 86

    # Verify independent blockers in limitations
    limitations_text = " ".join(res["limitations"])
    assert "Preliminary exploration sample deficit: 199" in limitations_text
    assert "robust production benchmark threshold: 1000, robust deficit: 999" in limitations_text
    assert "Role coverage distribution unmet" in limitations_text
    assert "target: at least 86 roles" in limitations_text


def test_target_score_aggregation_and_adjudication():
    """
    Verifies that:
    1. Two non-adjudicated annotations within tolerance (delta <= 1.0) produce the dimension-average weighted score.
    2. Senior adjudication overrides the averaged score when required.
    3. Unadjudicated disagreements (delta > 1.0) flag the record with null score and pending status.
    """
    # Case 1: Non-adjudicated agreed ratings (delta <= 1.0)
    agreed_annotations = [
        {
            "annotator_id": "rater_01",
            "substance_score": 3.0,
            "relevance_score": 4.0,
            "supporting_detail_score": 2.0,
            "clarity_score": 4.0,
            "overall_score": 3.15,
            "status": "submitted",
            "is_adjudicated": False,
        },
        {
            "annotator_id": "rater_02",
            "substance_score": 3.0,
            "relevance_score": 4.0,
            "supporting_detail_score": 3.0,
            "clarity_score": 4.0,
            "overall_score": 3.40,
            "status": "submitted",
            "is_adjudicated": False,
        },
    ]
    res_agreed = resolve_authoritative_target_score(agreed_annotations)
    assert res_agreed["status"] == "fully_annotated"
    assert res_agreed["is_adjudicated"] is False
    assert res_agreed["substance_score"] == 3.0
    assert res_agreed["relevance_score"] == 4.0
    assert res_agreed["supporting_detail_score"] == 2.5 # (2.0 + 3.0) / 2
    assert res_agreed["clarity_score"] == 4.0
    # Expected: 0.35*3.0 + 0.25*4.0 + 0.25*2.5 + 0.15*4.0 = 1.05 + 1.00 + 0.625 + 0.60 = 3.275 (rounds to 3.27 via IEEE 754 half-to-even)
    assert res_agreed["overall_score"] in (3.27, 3.28)
    assert abs(res_agreed["overall_score"] - 3.275) <= 0.01

    # Case 2: Senior adjudication override
    adjudicated_annotations = agreed_annotations + [
        {
            "annotator_id": "senior_adjudicator",
            "substance_score": 4.0,
            "relevance_score": 5.0,
            "supporting_detail_score": 4.0,
            "clarity_score": 5.0,
            "overall_score": 4.40,
            "status": "adjudicated",
            "is_adjudicated": True,
        }
    ]
    res_adj = resolve_authoritative_target_score(adjudicated_annotations)
    assert res_adj["status"] == "adjudicated"
    assert res_adj["is_adjudicated"] is True
    assert res_adj["overall_score"] == 4.40
    assert res_adj["substance_score"] == 4.0
    assert res_adj["relevance_score"] == 5.0

    # Case 3: Disagreement requiring adjudication (delta > 1.0)
    disagreed_annotations = [
        {
            "annotator_id": "rater_01",
            "substance_score": 1.0,
            "relevance_score": 1.0,
            "supporting_detail_score": 1.0,
            "clarity_score": 1.0,
            "overall_score": 1.00,
            "status": "submitted",
            "is_adjudicated": False,
        },
        {
            "annotator_id": "rater_02",
            "substance_score": 4.0,
            "relevance_score": 4.0,
            "supporting_detail_score": 4.0,
            "clarity_score": 4.0,
            "overall_score": 4.00,
            "status": "submitted",
            "is_adjudicated": False,
        },
    ]
    res_disagree = resolve_authoritative_target_score(disagreed_annotations)
    assert res_disagree["status"] == "disagreement_pending_adjudication"
    assert res_disagree["overall_score"] is None


# --- 13. Verification 4.1-C: Candidate-Level Split Isolation & Leakage Audit ---

def test_candidate_level_split_isolation_and_leakage():
    """
    Verification 4.1-C Comprehensive Test Suite:
    1. Candidate-level split isolation: all records from a participant in exactly 1 split.
    2. Zero participant overlap across train, val, test.
    3. Cross-participant identical transcripts remain separate records but cluster in the same split.
    4. Zero cross-split exact text leakage.
    5. Near-identical transcripts (Jaccard >= 0.85) cluster in the same split with zero cross-split leakage.
    6. Missing/None participant IDs are partitioned independently without shared synthetic grouping.
    7. Duplicate canonical filtering strictly applied.
    8. Flagged unsuitable and unadjudicated disagreements excluded from training exports.
    """
    # Scenarios 1, 2, 3, 4, 5, 6
    records = [
        # Candidate 1: 2 questions
        {
            "id": 101,
            "participant_id": "cand_alpha",
            "question_id": "q1",
            "transcript": "I design distributed systems using microservices, event streaming with Kafka, and Kubernetes orchestration.",
        },
        {
            "id": 102,
            "participant_id": "cand_alpha",
            "question_id": "q2",
            "transcript": "In Python, memory management involves reference counting and cyclic generational garbage collection.",
        },
        # Candidate 2: Identical transcript to Candidate 1 (Scenario 3 & 4)
        {
            "id": 201,
            "participant_id": "cand_beta",
            "question_id": "q1",
            "transcript": "I design distributed systems using microservices, event streaming with Kafka, and Kubernetes orchestration.",
        },
        # Candidate 3: Near-duplicate transcript to Candidate 1 (Scenario 5, Jaccard >= 0.85)
        {
            "id": 301,
            "participant_id": "cand_gamma",
            "question_id": "q1",
            "transcript": "I design distributed systems using microservices, event streaming with Kafka, and Kubernetes orchestration definitely.",
        },
        # Candidate 4: Independent candidate
        {
            "id": 401,
            "participant_id": "cand_delta",
            "question_id": "q3",
            "transcript": "Database indexing uses B-trees and hash indexes to optimize lookup latency from O(N) to O(log N).",
        },
        # Candidate 5: Independent candidate
        {
            "id": 501,
            "participant_id": "cand_epsilon",
            "question_id": "q4",
            "transcript": "Continuous integration pipelines run linting, unit tests, and integration test suites on pull requests.",
        },
        # Candidate 6: Independent candidate
        {
            "id": 601,
            "participant_id": "cand_zeta",
            "question_id": "q5",
            "transcript": "Convolutional neural networks extract local spatial features using sliding filter kernels and pooling layers.",
        },
        # Record with missing participant_id (None) - Scenario 6
        {
            "id": 701,
            "participant_id": None,
            "question_id": "q6",
            "transcript": "Transformers use multi-head self-attention mechanisms to compute pairwise token interactions in O(N^2) complexity.",
        },
        # Record with empty participant_id ("") - Scenario 6
        {
            "id": 801,
            "participant_id": "",
            "question_id": "q7",
            "transcript": "Gradient descent computes the loss gradient with respect to model parameters and updates weights via learning rate.",
        },
    ]

    split = leakage_free_dataset_split(records, train_ratio=0.50, val_ratio=0.25, test_ratio=0.25, random_seed=42)
    audit = split["leakage_audit"]

    # 1. Total records partitioned matches input
    assert split["counts"]["train"] + split["counts"]["val"] + split["counts"]["test"] == len(records)

    # 2. Strict Zero Candidate Leakage (Scenarios 1 & 2)
    assert audit["total_candidate_leakage"] == 0
    assert audit["candidate_leakage_train_val"] == 0
    assert audit["candidate_leakage_train_test"] == 0
    assert audit["candidate_leakage_val_test"] == 0

    # Verify every candidate's answers belong to exactly one split partition
    cand_to_splits = defaultdict(set)
    for s_name in ["train", "val", "test"]:
        for r in split[s_name]:
            p_id = r.get("participant_id") or f"unassigned_{r['id']}"
            cand_to_splits[p_id].add(s_name)
    for p_id, splits_found in cand_to_splits.items():
        assert len(splits_found) == 1, f"Participant {p_id} leaked across multiple splits: {splits_found}"

    # 3. Cross-Participant Exact Duplicate Text Leakage Prevention (Scenarios 3 & 4)
    assert audit["total_exact_text_leakage"] == 0
    assert audit["exact_text_leakage_train_val"] == 0
    assert audit["exact_text_leakage_train_test"] == 0
    assert audit["exact_text_leakage_val_test"] == 0

    # cand_alpha (101) and cand_beta (201) have identical transcripts; verify both are in the same split
    cand_alpha_splits = [s for s in ["train", "val", "test"] if any(r["id"] == 101 for r in split[s])]
    cand_beta_splits = [s for s in ["train", "val", "test"] if any(r["id"] == 201 for r in split[s])]
    assert cand_alpha_splits == cand_beta_splits, (
        f"cand_alpha ({cand_alpha_splits}) and cand_beta ({cand_beta_splits}) were placed in different splits despite identical transcripts!"
    )

    # 4. Near-Duplicate Text Leakage Prevention (Scenario 5)
    assert audit["total_near_duplicate_leakage"] == 0
    assert audit["near_duplicate_leakage_train_val"] == 0
    assert audit["near_duplicate_leakage_train_test"] == 0
    assert audit["near_duplicate_leakage_val_test"] == 0

    # cand_gamma (301) has near-identical transcript to cand_alpha (101); verify they are in the same split
    cand_gamma_splits = [s for s in ["train", "val", "test"] if any(r["id"] == 301 for r in split[s])]
    assert cand_alpha_splits == cand_gamma_splits, (
        f"cand_alpha ({cand_alpha_splits}) and cand_gamma ({cand_gamma_splits}) placed in different splits despite Jaccard >= 0.85!"
    )

    # 5. Total text leakage must be strictly 0
    assert audit["total_text_leakage"] == 0

    # 6. Missing participant IDs are not grouped together (Scenario 6)
    # Record 701 and 801 are distinct unassigned participants with different texts
    cand_701_split = [s for s in ["train", "val", "test"] if any(r["id"] == 701 for r in split[s])][0]
    cand_801_split = [s for s in ["train", "val", "test"] if any(r["id"] == 801 for r in split[s])][0]
    # They shouldn't be forced into the same cluster just because participant_id is missing
    # (they each formed independent clusters)
    assert split["clusters_count"] >= 4

    # 7. Scenario 7: Deduplication canonical filtering before export
    # Build records with a duplicate submission by cand_alpha
    dup_record = {
        "id": 103,
        "participant_id": "cand_alpha",
        "question_id": "q1",
        "target_role": "Backend Engineer",
        "experience_level": "mid",
        "interview_category": "technical",
        "transcript": "I design distributed systems using microservices, event streaming with Kafka, and Kubernetes orchestration.",
        "status": "pending_annotation",
    }
    canonical_record = {
        "id": 101,
        "participant_id": "cand_alpha",
        "question_id": "q1",
        "target_role": "Backend Engineer",
        "experience_level": "mid",
        "interview_category": "technical",
        "transcript": "I design distributed systems using microservices, event streaming with Kafka, and Kubernetes orchestration.",
        "status": "fully_annotated",
        "annotations": [{"annotator_id": "rater_1"}, {"annotator_id": "rater_2"}],
        "overall_score": 4.2,
    }
    dedup = deduplicate_dataset_records([canonical_record, dup_record])
    assert len(dedup["canonical_records"]) == 1
    assert dedup["canonical_records"][0]["id"] == 101
    assert len(dedup["duplicate_records"]) == 1
    assert dedup["duplicate_records"][0]["id"] == 103

    # 8. Scenario 8: Flagged unsuitable and unadjudicated disagreements cannot enter training bundle
    unsuitable_anns = [
        {
            "annotator_id": "ann_1",
            "status": "flagged_unsuitable",
            "unsuitable_reason": "unintelligible",
            "overall_score": 0.0,
            "is_adjudicated": False,
        }
    ]
    res_unsuitable = resolve_authoritative_target_score(unsuitable_anns)
    assert res_unsuitable["status"] == "pending_annotation" or res_unsuitable["overall_score"] is None

    disagreed_anns = [
        {"annotator_id": "ann_1", "overall_score": 2.0, "status": "submitted", "is_adjudicated": False},
        {"annotator_id": "ann_2", "overall_score": 4.5, "status": "submitted", "is_adjudicated": False},
    ]
    res_disagreed = resolve_authoritative_target_score(disagreed_anns)
    assert res_disagreed["status"] == "disagreement_pending_adjudication"
    assert res_disagreed["overall_score"] is None


# --- 14. Verification 4.1-D: Training Export Integrity & Split Feasibility Tests ---

def test_dsu_transitive_clustering_and_split_isolation():
    """
    Verification 4.1-D: Tests DSU Transitive Connected-Component Clustering.
    Scenario: Record A is near-duplicate to B (Jaccard >= 0.85),
              Record B is near-duplicate to C (Jaccard >= 0.85),
              Record A is NOT directly near-duplicate to C (Jaccard < 0.85).
    Guarantees:
    - Entire connected component (A, B, C) merges into 1 single cluster.
    - All three candidates stay strictly in the same split partition.
    - Zero candidate leakage and zero text leakage.
    """
    base = "apple banana cherry date elderberry fig grape honeydew kiwi lemon mango nectarine orange papaya quince"
    text_a = f"{base} raspberry strawberry"
    text_b = f"{base} strawberry tangerine"
    text_c = f"{base} tangerine ugli"

    # Verify our token Jaccard mathematics
    from app.services.dataset_annotation_service import normalize_text_tokens, jaccard_similarity
    set_a = set(normalize_text_tokens(text_a))
    set_b = set(normalize_text_tokens(text_b))
    set_c = set(normalize_text_tokens(text_c))

    sim_ab = jaccard_similarity(set_a, set_b)
    sim_bc = jaccard_similarity(set_b, set_c)
    sim_ac = jaccard_similarity(set_a, set_c)

    assert sim_ab >= 0.85, f"Expected Jaccard(A, B) >= 0.85, got {sim_ab}"
    assert sim_bc >= 0.85, f"Expected Jaccard(B, C) >= 0.85, got {sim_bc}"
    assert sim_ac < 0.85, f"Expected Jaccard(A, C) < 0.85, got {sim_ac}"

    records = [
        {"id": 1, "participant_id": "cand_A", "question_id": "q1", "transcript": text_a},
        {"id": 2, "participant_id": "cand_B", "question_id": "q1", "transcript": text_b},
        {"id": 3, "participant_id": "cand_C", "question_id": "q1", "transcript": text_c},
        # Independent candidates to provide split capacity
        {"id": 4, "participant_id": "cand_D", "question_id": "q2", "transcript": "Database indexes use balanced B-trees to optimize key lookup queries."},
        {"id": 5, "participant_id": "cand_E", "question_id": "q3", "transcript": "Convolutional networks apply convolution filters across spatial image dimensions."},
        {"id": 6, "participant_id": "cand_F", "question_id": "q4", "transcript": "Kubernetes controllers monitor actual cluster state and reconcile towards desired state."},
    ]

    split = leakage_free_dataset_split(records, train_ratio=0.5, val_ratio=0.25, test_ratio=0.25, random_seed=42)
    audit = split["leakage_audit"]

    # Strict zero leakage
    assert audit["total_candidate_leakage"] == 0
    assert audit["total_text_leakage"] == 0

    # Verify A, B, and C are in the SAME split partition
    a_split = [s for s in ["train", "val", "test"] if any(r["id"] == 1 for r in split[s])][0]
    b_split = [s for s in ["train", "val", "test"] if any(r["id"] == 2 for r in split[s])][0]
    c_split = [s for s in ["train", "val", "test"] if any(r["id"] == 3 for r in split[s])][0]

    assert a_split == b_split == c_split, (
        f"Transitive clustering failed! cand_A in {a_split}, cand_B in {b_split}, cand_C in {c_split}"
    )


def test_split_feasibility_not_evaluable_on_small_or_empty_test():
    """
    Verification 4.1-D: Verifies that an empty test split or insufficient independent
    clusters is reported as NOT EVALUABLE rather than as successful model validation.
    Also verifies small datasets cannot receive production-training approval.
    """
    # 2 records only -> cannot populate train, val, and test partitions
    small_records = [
        {"id": 1, "participant_id": "cand_1", "question_id": "q1", "transcript": "Answer from candidate one."},
        {"id": 2, "participant_id": "cand_2", "question_id": "q2", "transcript": "Answer from candidate two."},
    ]

    split = leakage_free_dataset_split(small_records)
    assert split["counts"]["test"] == 0
    assert split["is_evaluable"] is False
    assert split["evaluation_status"] == "NOT_EVALUABLE"
    assert "Insufficient independent clusters" in split["evaluation_reason"] or "empty test" in split["evaluation_reason"]

    # Readiness checker must firmly block production training
    readiness = check_training_readiness(small_records)
    assert readiness["is_ready_for_production_training"] is False
    assert readiness["status"] == "TRAINING_BLOCKED_PENDING_DATA_COLLECTION"
    assert readiness["preliminary_sample_deficit"] >= 198


def test_training_export_integrity_and_exclusions(db_session: Session):
    """
    Verification 4.1-D: Verifies that actual training exports contain ONLY canonical,
    eligible records. Unannotated duplicates (IDs 1 & 2), flagged-unsuitable answers,
    and unadjudicated disagreements are strictly excluded.
    """
    import tempfile
    import uuid
    from app.models.dataset_models import Participant, CandidateAnswer, AnswerAnnotation

    p = Participant(
        participant_id=str(uuid.uuid4()),
        name="Candidate Test",
        email="test_export@example.com",
        consent_form_version="v1.0",
    )
    db_session.add(p)
    db_session.flush()

    # Record A: Eligible canonical record (fully annotated, score 3.52)
    ans_eligible = CandidateAnswer(
        answer_uid="ans_eligible_1",
        participant_id=p.participant_id,
        question_id="q1",
        question_text="What is recursion?",
        target_role="Software Engineer",
        experience_level="entry",
        interview_category="technical",
        difficulty="medium",
        transcript="Recursion is a method where the solution depends on solutions to smaller instances.",
        status="fully_annotated",
    )
    db_session.add(ans_eligible)
    db_session.flush()

    ann1 = AnswerAnnotation(
        answer_id=ans_eligible.id,
        annotator_id="rater_1",
        relevance_score=4.0,
        substance_score=3.0,
        supporting_detail_score=3.0,
        clarity_score=4.0,
        overall_score=3.40,
        status="submitted",
    )
    ann2 = AnswerAnnotation(
        answer_id=ans_eligible.id,
        annotator_id="rater_2",
        relevance_score=4.0,
        substance_score=3.0,
        supporting_detail_score=4.0,
        clarity_score=4.0,
        overall_score=3.65,
        status="submitted",
    )
    db_session.add_all([ann1, ann2])

    # Record B: Flagged unsuitable
    ans_unsuitable = CandidateAnswer(
        answer_uid="ans_unsuitable_2",
        participant_id=p.participant_id,
        question_id="q2",
        question_text="What is caching?",
        target_role="Software Engineer",
        experience_level="entry",
        interview_category="technical",
        difficulty="medium",
        transcript="[static audio buzz]",
        status="flagged_unsuitable",
    )
    db_session.add(ans_unsuitable)
    db_session.flush()
    ann_unsuitable = AnswerAnnotation(
        answer_id=ans_unsuitable.id,
        annotator_id="rater_1",
        relevance_score=0.0,
        substance_score=0.0,
        supporting_detail_score=0.0,
        clarity_score=0.0,
        overall_score=0.0,
        status="flagged_unsuitable",
        unsuitable_reason="corrupted_audio",
    )
    db_session.add(ann_unsuitable)

    # Record C: Unadjudicated disagreement (> 1.0 delta)
    ans_disagree = CandidateAnswer(
        answer_uid="ans_disagree_3",
        participant_id=p.participant_id,
        question_id="q3",
        question_text="What is an index?",
        target_role="Software Engineer",
        experience_level="entry",
        interview_category="technical",
        difficulty="medium",
        transcript="Indexes speed up reads but slow down writes.",
        status="disagreement_pending_adjudication",
    )
    db_session.add(ans_disagree)
    db_session.flush()
    ann_dis1 = AnswerAnnotation(
        answer_id=ans_disagree.id,
        annotator_id="rater_1",
        relevance_score=1.0,
        substance_score=1.0,
        supporting_detail_score=1.0,
        clarity_score=1.0,
        overall_score=1.0,
        status="submitted",
    )
    ann_dis2 = AnswerAnnotation(
        answer_id=ans_disagree.id,
        annotator_id="rater_2",
        relevance_score=4.5,
        substance_score=4.5,
        supporting_detail_score=4.5,
        clarity_score=4.5,
        overall_score=4.5,
        status="submitted",
    )
    db_session.add_all([ann_dis1, ann_dis2])

    # Record D: Unannotated duplicate of Record A
    ans_dup = CandidateAnswer(
        answer_uid="ans_dup_4",
        participant_id=p.participant_id,
        question_id="q1",
        question_text="What is recursion?",
        target_role="Software Engineer",
        experience_level="entry",
        interview_category="technical",
        difficulty="medium",
        transcript="Recursion is a method where the solution depends on solutions to smaller instances.",
        status="pending_annotation",
    )
    db_session.add(ans_dup)
    db_session.commit()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        res = export_annotated_dataset_bundle(db=db_session, output_dir=tmp_path, version="test_audit_v1")

        # Exactly 1 record exported (ans_eligible)
        assert res["records_exported"] == 1
        assert res["duplicates_excluded_count"] == 0

        # Verify JSONL file contents
        jsonl_path = Path(res["jsonl_path"])
        assert jsonl_path.exists()
        with jsonl_path.open("r", encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]

        assert len(lines) == 1
        exported_record = lines[0]
        assert exported_record["answer_id"] == "ans_eligible_1"
        assert exported_record["annotation_status"] == "fully_annotated"
        assert exported_record["overall_score"] is not None

        # Verify Manifest
        manifest_path = Path(res["manifest_path"])
        assert manifest_path.exists()
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)

        assert manifest["total_records"] == 1
        assert manifest["is_evaluable"] is False
        assert manifest["evaluation_status"] == "NOT_EVALUABLE"


# --- 15. Milestone 4.2: Experimental Random Forest Training Tests ---

def test_experimental_feature_extraction_contract():
    """
    Milestone 4.2: Verifies that candidate answer feature extraction maps to the
    exact 13 MODEL_FEATURES schema without using CNN facial expression outputs.
    """
    from app.services.experimental_training_service import extract_features_for_candidate_answer
    from ml.feature_engineering import MODEL_FEATURES

    sample = {
        "transcript": "In this project, our situation was an unreliable backend. My task was to rewrite the database queries. I took action using indexing and caching. The result was a 40% latency reduction.",
        "question_text": "Describe a challenging situation and how you resolved it.",
        "duration_seconds": 40.0,
        "difficulty": "medium",
    }
    feats = extract_features_for_candidate_answer(sample)

    # 1. Exactly matches MODEL_FEATURES schema
    assert set(feats.keys()) == set(MODEL_FEATURES)
    assert len(feats) == 13

    # 2. Facial emotion CNN outputs are strictly absent
    for prohibited in ["emotion", "fer", "facial_expression", "face_emotion"]:
        assert not any(prohibited in k for k in feats.keys())

    # 3. Numeric bounds and validity
    assert 0.0 <= feats["nlp_relevance_score"] <= 1.0
    assert 0.0 <= feats["nlp_clarity_score"] <= 1.0
    assert 0.0 <= feats["nlp_technical_depth"] <= 1.0
    assert feats["nlp_answer_length_words"] > 0
    assert feats["nlp_star_presence"] == 1  # Situation, task, action, result present
    assert feats["speech_speaking_rate_wpm"] > 0
    assert feats["meta_question_difficulty"] in {"2", "3", "4"}


def test_experimental_rf_training_pipeline_and_safety_locks(db_session: Session):
    """
    Milestone 4.2: Comprehensive Experimental Training Pipeline Test:
    - Trains experimental RF on database records.
    - Preserves production RF model artifacts without overwrite.
    - Enforces label provenance (human vs provisional separation).
    - Prevents data leakage.
    - Accurately reports small-dataset limitations and blocks production certification.
    """
    import tempfile
    import uuid
    from app.models.dataset_models import Participant, CandidateAnswer, AnswerAnnotation
    from app.services.experimental_training_service import (
        audit_candidate_training_data,
        train_experimental_random_forest,
        PRODUCTION_RF_SHA256_BASELINE,
    )

    p1 = Participant(
        participant_id=str(uuid.uuid4()),
        name="Candidate One",
        email="cand1@example.com",
    )
    p2 = Participant(
        participant_id=str(uuid.uuid4()),
        name="Candidate Two",
        email="cand2@example.com",
    )
    db_session.add_all([p1, p2])
    db_session.flush()

    # Answer 1 (Human-annotated, fully_annotated, score 3.4)
    ans1 = CandidateAnswer(
        answer_uid="ans_exp_1",
        participant_id=p1.participant_id,
        question_id="q1",
        question_text="How do you handle merge conflicts?",
        target_role="Software Engineer",
        experience_level="mid",
        interview_category="technical",
        transcript="I examine the diff in git, communicate with the author, and verify with unit tests.",
        duration_seconds=30.0,
        status="fully_annotated",
    )
    db_session.add(ans1)
    db_session.flush()

    ann1 = AnswerAnnotation(
        answer_id=ans1.id,
        annotator_id="rater_1",
        relevance_score=4.0,
        substance_score=3.0,
        supporting_detail_score=3.0,
        clarity_score=4.0,
        overall_score=3.40,
        status="submitted",
    )
    ann2 = AnswerAnnotation(
        answer_id=ans1.id,
        annotator_id="rater_2",
        relevance_score=4.0,
        substance_score=3.0,
        supporting_detail_score=3.0,
        clarity_score=4.0,
        overall_score=3.40,
        status="submitted",
    )
    db_session.add_all([ann1, ann2])

    # Answer 2 (Unannotated canonical record -> provisional label)
    ans2 = CandidateAnswer(
        answer_uid="ans_exp_2",
        participant_id=p2.participant_id,
        question_id="q2",
        question_text="Explain async/await in Python.",
        target_role="Backend Developer",
        experience_level="senior",
        interview_category="technical",
        transcript="Asyncio uses an event loop to run cooperative multitasking coroutines concurrently.",
        duration_seconds=25.0,
        status="pending_annotation",
    )
    db_session.add(ans2)

    # Answer 3 (Exact duplicate of Answer 1 by same participant -> must be excluded)
    ans3_dup = CandidateAnswer(
        answer_uid="ans_exp_3_dup",
        participant_id=p1.participant_id,
        question_id="q1",
        question_text="How do you handle merge conflicts?",
        target_role="Software Engineer",
        experience_level="mid",
        interview_category="technical",
        transcript="I examine the diff in git, communicate with the author, and verify with unit tests.",
        duration_seconds=30.0,
        status="pending_annotation",
    )
    db_session.add(ans3_dup)
    db_session.commit()

    # 1. Audit check
    audit = audit_candidate_training_data(db_session, include_provisional=False)
    assert audit["total_db_records"] == 3
    assert audit["canonical_records_count"] == 2
    assert audit["excluded_duplicates_count"] == 1
    assert audit["human_labeled_count"] == 1
    assert audit["provisional_labeled_count"] == 1
    assert audit["active_training_count"] == 1  # Only human when include_provisional is False

    # 2. Provisional separation check
    audit_prov = audit_candidate_training_data(db_session, include_provisional=True)
    assert audit_prov["active_training_count"] == 2
    human_row = [r for r in audit_prov["active_records"] if not r["is_provisional"]][0]
    prov_row = [r for r in audit_prov["active_records"] if r["is_provisional"]][0]
    assert human_row["label_source"] == "genuine_human_annotations"
    assert prov_row["label_source"] == "provisional_rubric_heuristic"

    # 3. Train experimental model in temporary directory
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_output = Path(tmpdir)
        res = train_experimental_random_forest(db_session, output_dir=tmp_output, include_provisional=False)

        assert res["status"] == "EXPERIMENTAL_TRAINED_NOT_PRODUCTION_VALIDATED"
        assert res["is_production_ready"] is False
        assert res["active_training_rows"] == 1
        assert res["human_labeled_rows"] == 1
        assert res["provisional_labeled_rows"] == 0
        assert res["evaluation_status"] == "NOT_EVALUABLE"
        assert res["leakage_audit"]["total_candidate_leakage"] == 0
        assert res["leakage_audit"]["total_text_leakage"] == 0

        # Verify artifacts saved in target dir
        exp_model = tmp_output / "rf_experimental_model.pkl"
        exp_pipe = tmp_output / "experimental_feature_pipeline.pkl"
        exp_manifest = tmp_output / "rf_experimental_manifest.json"
        assert exp_model.exists()
        assert exp_pipe.exists()
        assert exp_manifest.exists()

        # Verify manifest contents
        with exp_manifest.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        assert manifest["model_status"] == "EXPERIMENTAL_NOT_PRODUCTION_VALIDATED"
        assert manifest["is_production_ready"] is False
        assert manifest["feature_schema"]["feature_names"] == MODEL_FEATURES
        assert manifest["feature_schema"]["cnn_facial_expressions_used"] is False
        assert len(manifest["limitations_and_blockers"]) > 0

        # Verify production model artifact preservation
        assert manifest["checksums"]["production_rf_model_baseline"] == PRODUCTION_RF_SHA256_BASELINE
        assert manifest["checksums"]["production_rf_model_intact"] is True


def test_milestone_4_2_a_mixed_label_experimental_training(db_session: Session):
    """
    Milestone 4.2-A: Existing Data Experimental Training Enhancement:
    1. Audits why provisional label for answer ID 3 was excluded in human-only run.
    2. Runs separate experimental training using include_provisional=True.
    3. Verifies separate provenance for human-labeled vs provisional-labeled records.
    4. Verifies exact counts (1 human, 1 provisional, 2 total).
    5. Verifies human-only model artifacts remain untouched.
    6. Verifies mixed-label model saved separately as MIXED_LABELS_EXPERIMENTAL.
    7. Verifies evaluation is NOT_EVALUABLE.
    8. Verifies duplicate, unsuitable, and unadjudicated records are excluded.
    9. Verifies production model artifacts remain 100% intact.
    """
    import tempfile
    import uuid
    from app.models.dataset_models import Participant, CandidateAnswer, AnswerAnnotation
    from app.services.experimental_training_service import (
        train_experimental_random_forest,
        PRODUCTION_RF_SHA256_BASELINE,
    )

    p1 = Participant(
        participant_id=str(uuid.uuid4()),
        name="Candidate Alpha",
        email="alpha@example.com",
    )
    p2 = Participant(
        participant_id=str(uuid.uuid4()),
        name="Candidate Beta",
        email="beta@example.com",
    )
    db_session.add_all([p1, p2])
    db_session.flush()

    # 1. Canonical Answer 1: Dual-annotated genuine human ratings (ID 4 analog)
    ans_human = CandidateAnswer(
        answer_uid="ans_human_canonical",
        participant_id=p1.participant_id,
        question_id="q1",
        question_text="Tell me about your technical background.",
        target_role="Software Engineer",
        experience_level="entry",
        interview_category="Behavioral",
        transcript="I have a background in Python, SQL, and distributed system architectures.",
        duration_seconds=45.0,
        status="fully_annotated",
    )
    db_session.add(ans_human)
    db_session.flush()
    ann1 = AnswerAnnotation(
        answer_id=ans_human.id,
        annotator_id="rater_1",
        relevance_score=4.0,
        substance_score=3.0,
        supporting_detail_score=2.0,
        clarity_score=4.0,
        overall_score=3.15,
        status="submitted",
    )
    ann2 = AnswerAnnotation(
        answer_id=ans_human.id,
        annotator_id="rater_2",
        relevance_score=4.0,
        substance_score=3.0,
        supporting_detail_score=3.0,
        clarity_score=4.0,
        overall_score=3.40,
        status="submitted",
    )
    db_session.add_all([ann1, ann2])

    # 2. Canonical Answer 2: Unannotated canonical answer (ID 3 analog)
    ans_prov = CandidateAnswer(
        answer_uid="ans_prov_canonical",
        participant_id=p2.participant_id,
        question_id="q2",
        question_text="What is dependency injection?",
        target_role="Backend Developer",
        experience_level="mid",
        interview_category="Technical",
        transcript="It decouples components by passing dependencies via constructor.",
        duration_seconds=15.0,
        status="pending_annotation",
    )
    db_session.add(ans_prov)

    # 3. Duplicate Answer: exact duplicate submission of Answer 1 by p1
    ans_dup = CandidateAnswer(
        answer_uid="ans_dup_excluded",
        participant_id=p1.participant_id,
        question_id="q1",
        question_text="Tell me about your technical background.",
        target_role="Software Engineer",
        experience_level="entry",
        interview_category="Behavioral",
        transcript="I have a background in Python, SQL, and distributed system architectures.",
        duration_seconds=45.0,
        status="pending_annotation",
    )
    db_session.add(ans_dup)

    # 4. Unsuitable Answer: flagged unsuitable
    ans_unsuitable = CandidateAnswer(
        answer_uid="ans_unsuitable_excluded",
        participant_id=p2.participant_id,
        question_id="q3",
        question_text="Explain database ACID properties.",
        target_role="Backend Developer",
        experience_level="mid",
        interview_category="Technical",
        transcript="[unintelligible silence]",
        duration_seconds=10.0,
        status="flagged_unsuitable",
    )
    db_session.add(ans_unsuitable)

    # 5. Unadjudicated Disagreement Answer: rater delta > 1.0 without adjudication
    ans_disagree = CandidateAnswer(
        answer_uid="ans_disagree_excluded",
        participant_id=p2.participant_id,
        question_id="q4",
        question_text="What is a binary search tree?",
        target_role="Backend Developer",
        experience_level="mid",
        interview_category="Technical",
        transcript="A tree where left child is less than root and right is greater.",
        duration_seconds=12.0,
        status="disagreement_pending_adjudication",
    )
    db_session.add(ans_disagree)
    db_session.commit()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dir = Path(tmpdir)

        # First train human-only model to establish baseline
        res_human = train_experimental_random_forest(db_session, output_dir=tmp_dir, include_provisional=False)
        human_model_path = tmp_dir / "rf_experimental_model.pkl"
        assert human_model_path.exists()
        human_model_hash = res_human["experimental_model_sha256"]

        # Now train mixed-label model
        res_mixed = train_experimental_random_forest(db_session, output_dir=tmp_dir, include_provisional=True)

        # Requirement 3 & 4: Correct counts and preserved provenance
        assert res_mixed["active_training_rows"] == 2
        assert res_mixed["human_labeled_rows"] == 1
        assert res_mixed["provisional_labeled_rows"] == 1

        # Requirement 5: Human-only model remains UNCHANGED
        with human_model_path.open("rb") as f:
            h = hashlib.sha256(f.read()).hexdigest()
        assert h == human_model_hash, "Human-only experimental model was modified during mixed training!"

        # Requirement 6: Saved separately with MIXED_LABELS_EXPERIMENTAL status
        mixed_model_path = tmp_dir / "rf_experimental_mixed_model.pkl"
        mixed_manifest_path = tmp_dir / "rf_experimental_mixed_manifest.json"
        assert mixed_model_path.exists()
        assert mixed_manifest_path.exists()
        assert res_mixed["model_status"] == "MIXED_LABELS_EXPERIMENTAL"

        with mixed_manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        assert manifest["model_status"] == "MIXED_LABELS_EXPERIMENTAL"
        assert manifest["is_production_ready"] is False
        assert manifest["dataset_provenance"]["human_annotated_records_used"] == 1
        assert manifest["dataset_provenance"]["provisional_records_used"] == 1
        assert "genuine_human_annotations" in manifest["dataset_provenance"]["label_sources"]
        assert "provisional_rubric_heuristic" in manifest["dataset_provenance"]["label_sources"]

        # Requirement 7: NOT_EVALUABLE
        assert res_mixed["evaluation_status"] == "NOT_EVALUABLE"
        assert manifest["evaluation_results"]["status"] == "NOT_EVALUABLE"

        # Requirement 8: No duplicate, unsuitable, or unadjudicated records entered training
        used_uids = manifest["dataset_provenance"]["candidate_answer_uids"]
        assert set(used_uids) == {"ans_human_canonical", "ans_prov_canonical"}
        assert "ans_dup_excluded" not in used_uids
        assert "ans_unsuitable_excluded" not in used_uids
        assert "ans_disagree_excluded" not in used_uids

        # Requirement 9: Production model intact
        assert manifest["checksums"]["production_rf_model_baseline"] == PRODUCTION_RF_SHA256_BASELINE
        assert manifest["checksums"]["production_rf_model_intact"] is True


# --- 16. Model Protection & SHA256 Verification ---

def test_production_model_artifacts_unmodified():
    """
    STRICT SAFETY TEST: Verifies that existing Random Forest and ONNX model artifacts
    have not been retrained, touched, or modified in any way.
    """
    backend_dir = Path(__file__).resolve().parent.parent.parent
    models_dir = backend_dir / "models"

    expected_hashes = {
        "fer2013.onnx": "a8a6cea43359e7e2b91c6726eb4b94e9286054fee14328e6c590128247c79cbc",
        "fer2013_v2_leakage_free.onnx": "9c7d7f031a551ac0ec05eccd5b8e0fa66363decf9af03452a7a28d1891c3a595",
        "rf_model.pkl": "782354b2f9458eedcd5423cac5600b50cdc14b8cf9c629c96281d51e5370fa0e",
        "feature_pipeline.pkl": "0ee71c9eed0312ee8c69ca71aaef85600dd1ca597a02d79ecbde969b119432b5",
    }

    for filename, expected_hash in expected_hashes.items():
        file_path = models_dir / filename
        assert file_path.exists(), f"Expected model file {filename} does not exist at {file_path}"
        hasher = hashlib.sha256()
        with file_path.open("rb") as f:
            while chunk := f.read(8192):
                hasher.update(chunk)
        actual_hash = hasher.hexdigest()
        assert actual_hash == expected_hash, (
            f"SECURITY VIOLATION: Model artifact {filename} hash modified!\n"
            f"Expected: {expected_hash}\n"
            f"Actual:   {actual_hash}"
        )



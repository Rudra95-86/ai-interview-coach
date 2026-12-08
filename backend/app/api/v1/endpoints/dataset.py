import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api import deps
from app.models.dataset_models import (
    Participant,
    CandidateAnswer,
    AnswerAnnotation,
    AnnotationAuditLog,
    DatasetAnswer,
    HumanRating,
)
from app.schemas.dataset_schemas import (
    ParticipantCreate,
    ParticipantResponse,
    CandidateAnswerCreate,
    CandidateAnswerResponse,
    AnswerAnnotationCreate,
    AnswerAnnotationUpdate,
    AnswerAnnotationResponse,
    AnnotationAuditLogResponse,
    AnnotationAdjudicationCreate,
    FlagUnsuitableCreate,
    DatasetExportRequest,
    DatasetAnswerCreate,
    HumanRatingCreate,
)
from app.services.dataset_annotation_service import (
    create_or_update_annotation,
    adjudicate_answer_annotation,
    flag_answer_unsuitable,
    compute_inter_annotator_agreement,
    compute_role_coverage,
    check_training_readiness,
    export_annotated_dataset_bundle,
    detect_duplicates,
    deduplicate_dataset_records,
    resolve_authoritative_target_score,
    validate_dataset_records,
)

router = APIRouter()


# ============================================================================
# 1. PARTICIPANT REGISTRY & PII ISOLATION
# ============================================================================

@router.post("/participants/", response_model=dict, status_code=status.HTTP_201_CREATED)
def register_participant(participant: ParticipantCreate, db: Session = Depends(deps.get_db)):
    """
    Registers a participant and securely isolates PII.
    Returns ONLY the anonymous UUID for the client to use in subsequent requests.
    """
    db_participant = Participant(
        name=participant.name,
        email=participant.email,
        consent_form_version=participant.consent_form_version,
    )
    db.add(db_participant)
    db.commit()
    db.refresh(db_participant)

    return {"participant_id": str(db_participant.participant_id)}


# ============================================================================
# 2. CANDIDATE ANSWER INTAKE & RETRIEVAL
# ============================================================================

@router.post("/candidate-answers/", response_model=CandidateAnswerResponse, status_code=status.HTTP_201_CREATED)
def submit_candidate_answer(answer: CandidateAnswerCreate, db: Session = Depends(deps.get_db)):
    """
    Ingests an anonymized candidate interview answer linked to a participant UUID.
    Validates transcript presence and rubric dimension metadata.
    """
    participant_str = str(answer.participant_id)
    # Verify participant exists
    part = db.query(Participant).filter(Participant.participant_id == participant_str).first()
    if not part:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Participant with id '{participant_str}' not found. Register participant first.",
        )

    db_answer = CandidateAnswer(
        participant_id=participant_str,
        question_id=answer.question_id,
        question_text=answer.question_text.strip(),
        target_role=answer.target_role.strip(),
        experience_level=answer.experience_level.strip().lower(),
        interview_category=answer.interview_category.strip(),
        difficulty=answer.difficulty.strip().lower(),
        transcript=answer.transcript.strip(),
        duration_seconds=answer.duration_seconds,
        audio_path=answer.audio_path,
        video_path=answer.video_path,
        source=answer.source,
        consent_version=answer.consent_version,
        status="pending_annotation",
    )
    db.add(db_answer)
    db.commit()
    db.refresh(db_answer)

    return CandidateAnswerResponse(
        id=db_answer.id,
        answer_uid=db_answer.answer_uid,
        participant_id=str(db_answer.participant_id),
        question_id=db_answer.question_id,
        question_text=db_answer.question_text,
        target_role=db_answer.target_role,
        experience_level=db_answer.experience_level,
        interview_category=db_answer.interview_category,
        difficulty=db_answer.difficulty,
        transcript=db_answer.transcript,
        duration_seconds=db_answer.duration_seconds,
        source=db_answer.source,
        status=db_answer.status,
        created_at=db_answer.created_at,
        annotation_count=0,
        annotations=[],
    )


@router.get("/candidate-answers/", response_model=List[CandidateAnswerResponse])
def list_candidate_answers(
    target_role: Optional[str] = Query(None, description="Filter by target role"),
    experience_level: Optional[str] = Query(None, description="Filter by experience level: entry, mid, senior"),
    interview_category: Optional[str] = Query(None, description="Filter by category"),
    status_filter: Optional[str] = Query(None, alias="status", description="Filter by annotation status"),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(deps.get_db),
):
    """
    Lists candidate answers with optional filtering by role, experience level, and annotation status.
    """
    query = db.query(CandidateAnswer)
    if target_role:
        query = query.filter(CandidateAnswer.target_role == target_role)
    if experience_level:
        query = query.filter(CandidateAnswer.experience_level == experience_level.lower())
    if interview_category:
        query = query.filter(CandidateAnswer.interview_category == interview_category)
    if status_filter:
        query = query.filter(CandidateAnswer.status == status_filter)

    items = query.order_by(CandidateAnswer.id.desc()).offset(offset).limit(limit).all()

    results = []
    for item in items:
        anns = db.query(AnswerAnnotation).filter(AnswerAnnotation.answer_id == item.id).all()
        ann_dicts = [
            {
                "id": a.id,
                "annotation_uid": a.annotation_uid,
                "annotator_id": a.annotator_id,
                "relevance_score": a.relevance_score,
                "substance_score": a.substance_score,
                "supporting_detail_score": a.supporting_detail_score,
                "clarity_score": a.clarity_score,
                "overall_score": a.overall_score,
                "status": a.status,
                "is_adjudicated": a.is_adjudicated,
                "created_at": a.created_at.isoformat() if a.created_at else None,
            }
            for a in anns
        ]
        results.append(
            CandidateAnswerResponse(
                id=item.id,
                answer_uid=item.answer_uid,
                participant_id=str(item.participant_id),
                question_id=item.question_id,
                question_text=item.question_text,
                target_role=item.target_role,
                experience_level=item.experience_level,
                interview_category=item.interview_category,
                difficulty=item.difficulty,
                transcript=item.transcript,
                duration_seconds=item.duration_seconds,
                source=item.source,
                status=item.status,
                created_at=item.created_at,
                annotation_count=len(anns),
                annotations=ann_dicts,
            )
        )
    return results


@router.get("/candidate-answers/{answer_id}", response_model=CandidateAnswerResponse)
def get_candidate_answer(answer_id: int, db: Session = Depends(deps.get_db)):
    """
    Retrieves a single candidate answer with all associated human annotations and audit status.
    """
    item = db.query(CandidateAnswer).filter(CandidateAnswer.id == answer_id).first()
    if not item:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"CandidateAnswer id={answer_id} not found.",
        )

    anns = db.query(AnswerAnnotation).filter(AnswerAnnotation.answer_id == item.id).all()
    ann_dicts = [
        {
            "id": a.id,
            "annotation_uid": a.annotation_uid,
            "annotator_id": a.annotator_id,
            "relevance_score": a.relevance_score,
            "substance_score": a.substance_score,
            "supporting_detail_score": a.supporting_detail_score,
            "clarity_score": a.clarity_score,
            "overall_score": a.overall_score,
            "justification": a.justification,
            "status": a.status,
            "unsuitable_reason": a.unsuitable_reason,
            "is_adjudicated": a.is_adjudicated,
            "adjudicator_id": a.adjudicator_id,
            "adjudication_notes": a.adjudication_notes,
            "created_at": a.created_at.isoformat() if a.created_at else None,
            "updated_at": a.updated_at.isoformat() if a.updated_at else None,
        }
        for a in anns
    ]

    return CandidateAnswerResponse(
        id=item.id,
        answer_uid=item.answer_uid,
        participant_id=str(item.participant_id),
        question_id=item.question_id,
        question_text=item.question_text,
        target_role=item.target_role,
        experience_level=item.experience_level,
        interview_category=item.interview_category,
        difficulty=item.difficulty,
        transcript=item.transcript,
        duration_seconds=item.duration_seconds,
        source=item.source,
        status=item.status,
        created_at=item.created_at,
        annotation_count=len(anns),
        annotations=ann_dicts,
    )


# ============================================================================
# 3. HUMAN ANNOTATION, REVISION & ADJUDICATION WORKFLOW
# ============================================================================

@router.post("/candidate-answers/{answer_id}/annotations/", response_model=AnswerAnnotationResponse, status_code=status.HTTP_201_CREATED)
def submit_answer_annotation(
    answer_id: int,
    payload: AnswerAnnotationCreate,
    db: Session = Depends(deps.get_db),
):
    """
    Submits a human annotation on the 4-dimension rubric for a candidate answer.
    Computes overall rubric score and records audit trail.
    """
    try:
        ann = create_or_update_annotation(
            db=db,
            answer_id=answer_id,
            annotator_id=payload.annotator_id,
            relevance=payload.relevance_score,
            substance=payload.substance_score,
            supporting_detail=payload.supporting_detail_score,
            clarity=payload.clarity_score,
            justification=payload.justification,
            status=payload.status,
            unsuitable_reason=payload.unsuitable_reason,
            revision_reason="Initial annotation submission",
        )
        return ann
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.put("/annotations/{annotation_id}", response_model=AnswerAnnotationResponse)
def revise_annotation(
    annotation_id: int,
    payload: AnswerAnnotationUpdate,
    db: Session = Depends(deps.get_db),
):
    """
    Revises an existing human annotation. Requires an audited revision reason.
    """
    existing = db.query(AnswerAnnotation).filter(AnswerAnnotation.id == annotation_id).first()
    if not existing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"AnswerAnnotation id={annotation_id} not found.",
        )

    rel = payload.relevance_score if payload.relevance_score is not None else existing.relevance_score
    sub = payload.substance_score if payload.substance_score is not None else existing.substance_score
    supp = payload.supporting_detail_score if payload.supporting_detail_score is not None else existing.supporting_detail_score
    clar = payload.clarity_score if payload.clarity_score is not None else existing.clarity_score
    just = payload.justification if payload.justification is not None else existing.justification
    st = payload.status if payload.status is not None else existing.status
    uns = payload.unsuitable_reason if payload.unsuitable_reason is not None else existing.unsuitable_reason

    try:
        updated = create_or_update_annotation(
            db=db,
            answer_id=existing.answer_id,
            annotator_id=existing.annotator_id,
            relevance=rel,
            substance=sub,
            supporting_detail=supp,
            clarity=clar,
            justification=just,
            status=st,
            unsuitable_reason=uns,
            revision_reason=payload.revision_reason,
        )
        return updated
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.post("/candidate-answers/{answer_id}/flag-unsuitable", response_model=AnswerAnnotationResponse)
def flag_candidate_answer_unsuitable(
    answer_id: int,
    payload: FlagUnsuitableCreate,
    db: Session = Depends(deps.get_db),
):
    """
    Marks an answer as unsuitable for annotation (e.g. unintelligible audio, blank response, off-topic).
    """
    try:
        ann = flag_answer_unsuitable(
            db=db,
            answer_id=answer_id,
            annotator_id=payload.annotator_id,
            unsuitable_reason=payload.unsuitable_reason,
            justification=payload.justification,
        )
        return ann
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.post("/candidate-answers/{answer_id}/adjudicate", response_model=AnswerAnnotationResponse)
def adjudicate_annotation_disagreement(
    answer_id: int,
    payload: AnnotationAdjudicationCreate,
    db: Session = Depends(deps.get_db),
):
    """
    Senior reviewer adjudication for answers with annotator disagreement delta > 1.0.
    """
    try:
        ann = adjudicate_answer_annotation(
            db=db,
            answer_id=answer_id,
            adjudicator_id=payload.adjudicator_id,
            relevance=payload.relevance_score,
            substance=payload.substance_score,
            supporting_detail=payload.supporting_detail_score,
            clarity=payload.clarity_score,
            adjudication_notes=payload.adjudication_notes,
        )
        return ann
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))


@router.get("/annotations/{annotation_id}/audit-trail", response_model=List[AnnotationAuditLogResponse])
def get_annotation_audit_trail(annotation_id: int, db: Session = Depends(deps.get_db)):
    """
    Retrieves full audit log history for a specific annotation.
    """
    logs = db.query(AnnotationAuditLog).filter(
        AnnotationAuditLog.annotation_id == annotation_id
    ).order_by(AnnotationAuditLog.timestamp.asc()).all()

    results = []
    for log in logs:
        prev = json.loads(log.previous_scores) if log.previous_scores else None
        new_sc = json.loads(log.new_scores) if log.new_scores else None
        results.append(
            AnnotationAuditLogResponse(
                id=log.id,
                annotation_id=log.annotation_id,
                annotator_id=log.annotator_id,
                action=log.action,
                previous_scores=prev,
                new_scores=new_sc,
                revision_reason=log.revision_reason,
                timestamp=log.timestamp,
            )
        )
    return results


# ============================================================================
# 4. DATASET QUALITY, AGREEMENT, ROLE COVERAGE & READINESS
# ============================================================================

@router.get("/coverage")
def get_role_coverage_audit(db: Session = Depends(deps.get_db)):
    """
    Audits coverage across all 107 canonical roles, experience levels, categories, and score distributions.
    """
    answers = db.query(CandidateAnswer).all()
    records = []
    for a in answers:
        anns = db.query(AnswerAnnotation).filter(AnswerAnnotation.answer_id == a.id).all()
        score_info = resolve_authoritative_target_score(anns)
        records.append({
            "id": a.id,
            "answer_id": a.id,
            "answer_uid": a.answer_uid,
            "participant_id": str(a.participant_id),
            "question_id": a.question_id,
            "question_text": a.question_text,
            "transcript": a.transcript,
            "target_role": a.target_role,
            "experience_level": a.experience_level,
            "interview_category": a.interview_category,
            "difficulty": a.difficulty,
            "overall_score": score_info["overall_score"],
            "status": score_info["status"] if score_info["overall_score"] is not None else a.status,
            "annotations": [
                {
                    "annotator_id": ann.annotator_id,
                    "overall_score": ann.overall_score,
                    "status": ann.status,
                }
                for ann in anns
            ],
        })

    return compute_role_coverage(records)


@router.get("/inter-annotator-agreement")
def get_inter_annotator_agreement_metrics(db: Session = Depends(deps.get_db)):
    """
    Calculates MAE, Pearson r, and disagreement distributions for dual-annotated candidate answers.
    """
    anns = db.query(AnswerAnnotation).filter(
        AnswerAnnotation.status.in_(["submitted", "adjudicated"])
    ).all()

    by_answer: Dict[int, List[Dict[str, Any]]] = {}
    for a in anns:
        by_answer.setdefault(a.answer_id, []).append({
            "annotator_id": a.annotator_id,
            "relevance_score": a.relevance_score,
            "substance_score": a.substance_score,
            "supporting_detail_score": a.supporting_detail_score,
            "clarity_score": a.clarity_score,
            "overall_score": a.overall_score,
            "status": a.status,
            "is_adjudicated": a.is_adjudicated,
        })

    return compute_inter_annotator_agreement(by_answer)


@router.get("/duplicates")
def get_dataset_duplicates_audit(db: Session = Depends(deps.get_db)):
    """
    Audits exact and near duplicates across all CandidateAnswer records.
    Returns duplicate groups, canonical records selected, and excluded duplicates.
    """
    answers = db.query(CandidateAnswer).all()
    records = []
    for a in answers:
        anns = db.query(AnswerAnnotation).filter(AnswerAnnotation.answer_id == a.id).all()
        submitted = [ann for ann in anns if ann.status in {"submitted", "adjudicated"}]
        score_info = resolve_authoritative_target_score(anns)
        records.append({
            "id": a.id,
            "answer_id": a.id,
            "answer_uid": a.answer_uid,
            "participant_id": str(a.participant_id),
            "question_id": a.question_id,
            "question_text": a.question_text,
            "target_role": a.target_role,
            "experience_level": a.experience_level,
            "interview_category": a.interview_category,
            "difficulty": a.difficulty,
            "transcript": a.transcript,
            "status": score_info["status"] if score_info["overall_score"] is not None else a.status,
            "overall_score": score_info["overall_score"],
            "annotations": [
                {
                    "annotator_id": ann.annotator_id,
                    "overall_score": ann.overall_score,
                    "status": ann.status,
                }
                for ann in submitted
            ],
            "created_at": a.created_at.isoformat() if a.created_at else None,
        })
    return deduplicate_dataset_records(records)


@router.get("/training-readiness")
def get_training_readiness_audit(db: Session = Depends(deps.get_db)):
    """
    Empirically audits whether collected human-labelled data meets Random Forest retraining criteria.
    Never claims readiness without meeting strict coverage, quality, and volume thresholds.
    """
    answers = db.query(CandidateAnswer).all()
    records = []
    anns_by_ans: Dict[int, List[Dict[str, Any]]] = {}

    for a in answers:
        anns = db.query(AnswerAnnotation).filter(AnswerAnnotation.answer_id == a.id).all()
        submitted = [ann for ann in anns if ann.status in {"submitted", "adjudicated"}]
        score_info = resolve_authoritative_target_score(anns)
        ann_dicts = [
            {
                "annotator_id": ann.annotator_id,
                "relevance_score": ann.relevance_score,
                "substance_score": ann.substance_score,
                "supporting_detail_score": ann.supporting_detail_score,
                "clarity_score": ann.clarity_score,
                "overall_score": ann.overall_score,
                "status": ann.status,
            }
            for ann in submitted
        ]
        anns_by_ans[a.id] = ann_dicts

        records.append({
            "id": a.id,
            "answer_id": a.id,
            "answer_uid": a.answer_uid,
            "participant_id": str(a.participant_id),
            "question_id": a.question_id,
            "question_text": a.question_text,
            "target_role": a.target_role,
            "experience_level": a.experience_level,
            "interview_category": a.interview_category,
            "difficulty": a.difficulty,
            "transcript": a.transcript,
            "overall_score": score_info["overall_score"],
            "status": score_info["status"] if score_info["overall_score"] is not None else a.status,
            "annotations": ann_dicts,
        })

    coverage = compute_role_coverage(records)
    agreement = compute_inter_annotator_agreement(anns_by_ans)
    res = check_training_readiness(records, agreement_data=agreement, coverage_data=coverage)

    # Check registered participants in database
    reg_participants_count = db.query(Participant).count()
    res["total_registered_participants"] = reg_participants_count
    if res["unique_participants_count"] == 0 and reg_participants_count > 0:
        res["unique_participants_count"] = reg_participants_count

    return res


@router.post("/export")
def export_dataset(payload: Optional[DatasetExportRequest] = None, db: Session = Depends(deps.get_db)):
    """
    Exports clean, validated, split dataset bundle with SHA-256 provenance manifest to data/annotations/.
    """
    version = payload.version if payload else "v1.0"
    base_dir = Path(__file__).resolve().parent.parent.parent.parent
    output_dir = base_dir / "data" / "annotations"
    try:
        bundle_info = export_annotated_dataset_bundle(
            db=db,
            output_dir=output_dir,
            version=version,
        )
        return bundle_info
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to export dataset bundle: {str(e)}",
        )


# ============================================================================
# 5. LEGACY PHASE 15 ENDPOINTS (Preserved for 100% backward compatibility)
# ============================================================================

@router.post("/answers/", response_model=dict)
def submit_dataset_answer(answer: DatasetAnswerCreate, db: Session = Depends(deps.get_db)):
    """
    Saves an interview answer to the legacy dataset table.
    """
    db_answer = DatasetAnswer(**answer.model_dump())
    db.add(db_answer)
    db.commit()
    db.refresh(db_answer)
    return {"answer_id": db_answer.id}


@router.post("/answers/{answer_id}/ratings/")
def submit_human_rating(answer_id: int, rating: HumanRatingCreate, db: Session = Depends(deps.get_db)):
    """
    Allows multiple human evaluators to submit legacy 1-5 scale ratings for a specific answer.
    """
    answer = db.query(DatasetAnswer).filter(DatasetAnswer.id == answer_id).first()
    if not answer:
        raise HTTPException(status_code=404, detail="Answer not found in dataset")

    existing_rating = db.query(HumanRating).filter(
        HumanRating.answer_id == answer_id,
        HumanRating.evaluator_id == rating.evaluator_id,
    ).first()

    if existing_rating:
        for k, v in rating.model_dump().items():
            setattr(existing_rating, k, v)
        db.commit()
        return {"status": "updated", "evaluator": rating.evaluator_id, "rating_id": existing_rating.id}

    db_rating = HumanRating(answer_id=answer_id, **rating.model_dump())
    db.add(db_rating)
    db.commit()
    return {"status": "success", "evaluator": rating.evaluator_id, "rating_id": db_rating.id}


@router.get("/inter-rater-agreement")
def get_inter_rater_agreement(db: Session = Depends(deps.get_db)):
    """
    Calculates legacy inter-rater agreement metrics across DatasetAnswer/HumanRating.
    """
    all_ratings = db.query(HumanRating).all()
    evaluator_ids = list(set(r.evaluator_id for r in all_ratings))
    answer_ids = list(set(r.answer_id for r in all_ratings))

    ratings_by_answer: dict[int, list[HumanRating]] = {}
    for r in all_ratings:
        ratings_by_answer.setdefault(r.answer_id, []).append(r)

    multi_rated = {aid: r_list for aid, r_list in ratings_by_answer.items() if len(r_list) >= 2}

    if len(multi_rated) < 5:
        return {
            "status": "insufficient_data",
            "evaluator_count": len(evaluator_ids),
            "total_answers_rated": len(answer_ids),
            "multi_rated_answers_count": len(multi_rated),
            "min_required_multi_rated": 5,
            "message": "At least 5 answers rated independently by 2 or more evaluators are required to compute inter-rater agreement.",
            "acceptance_criteria": "Pearson r >= 0.70 or Cohen's Kappa >= 0.60 across independent ratings.",
        }

    diffs = []
    for aid, r_list in multi_rated.items():
        diffs.append(abs(r_list[0].overall - r_list[1].overall))

    mean_diff = float(sum(diffs) / len(diffs))
    return {
        "status": "computed",
        "evaluator_count": len(evaluator_ids),
        "total_answers_rated": len(answer_ids),
        "multi_rated_answers_count": len(multi_rated),
        "mean_absolute_difference": round(mean_diff, 2),
        "agreement_level": "strong" if mean_diff <= 0.5 else "moderate" if mean_diff <= 1.0 else "weak",
    }

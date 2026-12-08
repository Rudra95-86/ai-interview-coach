import datetime
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.models.dataset_models import (
    Participant,
    CandidateAnswer,
    AnswerAnnotation,
    AnnotationAuditLog,
)
from app.services.role_service import _find_question_bank_path


# --- 1. Rubric Weights & Calculation ---
RUBRIC_WEIGHTS = {
    "substance": 0.35,          # 35%
    "relevance": 0.25,          # 25%
    "supporting_detail": 0.25,  # 25%
    "clarity": 0.15,            # 15%
}

RUBRIC_GUIDELINES = {
    "substance": {
        "weight": 0.35,
        "description": "Depth of core technical/behavioral concepts, completeness of explanation, and technical accuracy.",
        "levels": {
            "5.0": "Exemplary depth, thorough reasoning, accurate principles, concrete mechanics.",
            "3.0": "Adequate substance; covers main concept but omits edge cases, trade-offs, or deeper principles.",
            "1.0": "Superficial or factually incorrect claims; fails to address the subject substance.",
        },
    },
    "relevance": {
        "weight": 0.25,
        "description": "Directness of addressing the specific question asked without deflecting or rambling.",
        "levels": {
            "5.0": "Directly and fully answers the prompt from the first sentence; maintains strict focus.",
            "3.0": "Partially addresses the prompt; includes tangential points or slight deflection.",
            "1.0": "Completely off-topic, refuses to answer, or discusses unrelated concepts.",
        },
    },
    "supporting_detail": {
        "weight": 0.25,
        "description": "Concrete examples, metrics, architecture decisions, tools, or first-person actions.",
        "levels": {
            "5.0": "Specific tools, first-person actions, and quantified before/after outcomes.",
            "3.0": "Generic tools or team actions mentioned without concrete personal ownership or metrics.",
            "1.0": "Vague generalities; zero examples, tools, numbers, or actionable context.",
        },
    },
    "clarity": {
        "weight": 0.15,
        "description": "Structural organization, direct language, low verbal hesitation, comprehensible flow.",
        "levels": {
            "5.0": "Structured opening, logical progression, decisive active verbs, low filler words.",
            "3.0": "Understandable but disorganized or repetitive; moderate hesitation or rambling.",
            "1.0": "Fragmented, unintelligible, highly rambling, or inaudible phrasing.",
        },
    },
}


def calculate_rubric_overall_score(
    substance: float,
    relevance: float,
    supporting_detail: float,
    clarity: float,
) -> float:
    """
    Computes weighted overall score strictly adhering to the 4-dimension rubric:
    Substance 35%, Relevance 25%, Supporting Detail 25%, Clarity 15%.
    Bounded strictly in [0.0, 5.0], rounded to 2 decimal places.
    """
    raw = (
        RUBRIC_WEIGHTS["substance"] * substance
        + RUBRIC_WEIGHTS["relevance"] * relevance
        + RUBRIC_WEIGHTS["supporting_detail"] * supporting_detail
        + RUBRIC_WEIGHTS["clarity"] * clarity
    )
    clamped = max(0.0, min(5.0, raw))
    return round(clamped, 2)


def validate_score_bounds(score: float, field_name: str) -> None:
    if not isinstance(score, (int, float)) or math.isnan(score) or math.isinf(score):
        raise ValueError(f"Invalid score for {field_name}: must be a finite number.")
    if score < 0.0 or score > 5.0:
        raise ValueError(f"Score for {field_name} must be between 0.0 and 5.0, got {score}.")


# --- 2. Annotation & Audit Operations ---

def create_or_update_annotation(
    db: Session,
    answer_id: int,
    annotator_id: str,
    relevance: float,
    substance: float,
    supporting_detail: float,
    clarity: float,
    justification: Optional[str] = None,
    status: str = "submitted",
    unsuitable_reason: Optional[str] = None,
    revision_reason: Optional[str] = None,
) -> AnswerAnnotation:
    """
    Creates a new human annotation or updates an existing one with full audit logging.
    """
    validate_score_bounds(relevance, "relevance_score")
    validate_score_bounds(substance, "substance_score")
    validate_score_bounds(supporting_detail, "supporting_detail_score")
    validate_score_bounds(clarity, "clarity_score")

    answer = db.query(CandidateAnswer).filter(CandidateAnswer.id == answer_id).first()
    if not answer:
        raise ValueError(f"CandidateAnswer id={answer_id} not found.")

    overall = calculate_rubric_overall_score(
        substance=substance,
        relevance=relevance,
        supporting_detail=supporting_detail,
        clarity=clarity,
    )

    existing = db.query(AnswerAnnotation).filter(
        AnswerAnnotation.answer_id == answer_id,
        AnswerAnnotation.annotator_id == annotator_id,
    ).first()

    scores_dict = {
        "relevance": relevance,
        "substance": substance,
        "supporting_detail": supporting_detail,
        "clarity": clarity,
        "overall": overall,
    }

    if existing:
        prev_scores = {
            "relevance": existing.relevance_score,
            "substance": existing.substance_score,
            "supporting_detail": existing.supporting_detail_score,
            "clarity": existing.clarity_score,
            "overall": existing.overall_score,
        }
        if not revision_reason or len(revision_reason.strip()) < 5:
            raise ValueError("A revision_reason of at least 5 characters is required to update an existing annotation.")

        existing.relevance_score = relevance
        existing.substance_score = substance
        existing.supporting_detail_score = supporting_detail
        existing.clarity_score = clarity
        existing.overall_score = overall
        existing.justification = justification
        existing.status = status
        existing.unsuitable_reason = unsuitable_reason
        existing.updated_at = datetime.datetime.utcnow()

        audit = AnnotationAuditLog(
            annotation_id=existing.id,
            annotator_id=annotator_id,
            action="update",
            previous_scores=json.dumps(prev_scores),
            new_scores=json.dumps(scores_dict),
            revision_reason=revision_reason.strip(),
            timestamp=datetime.datetime.utcnow(),
        )
        db.add(audit)
        target_annotation = existing
    else:
        new_ann = AnswerAnnotation(
            answer_id=answer_id,
            annotator_id=annotator_id,
            relevance_score=relevance,
            substance_score=substance,
            supporting_detail_score=supporting_detail,
            clarity_score=clarity,
            overall_score=overall,
            justification=justification,
            status=status,
            unsuitable_reason=unsuitable_reason,
            created_at=datetime.datetime.utcnow(),
            updated_at=datetime.datetime.utcnow(),
        )
        db.add(new_ann)
        db.flush()

        audit = AnnotationAuditLog(
            annotation_id=new_ann.id,
            annotator_id=annotator_id,
            action="create",
            previous_scores=None,
            new_scores=json.dumps(scores_dict),
            revision_reason=revision_reason.strip() if revision_reason else "Initial annotation submission",
            timestamp=datetime.datetime.utcnow(),
        )
        db.add(audit)
        target_annotation = new_ann

    # Recompute answer status based on total annotations
    all_anns = db.query(AnswerAnnotation).filter(
        AnswerAnnotation.answer_id == answer_id
    ).all()

    if any(a.status == "flagged_unsuitable" for a in all_anns):
        answer.status = "flagged_unsuitable"
    else:
        submitted_anns = [a for a in all_anns if a.status in ["submitted", "adjudicated"]]
        if len(submitted_anns) == 1:
            answer.status = "partially_annotated"
        elif len(submitted_anns) >= 2:
            scores = [a.overall_score for a in submitted_anns]
            delta = max(scores) - min(scores)
            if delta > 1.0:
                answer.status = "disagreement_pending_adjudication"
            else:
                answer.status = "fully_annotated"

    db.commit()
    db.refresh(target_annotation)
    return target_annotation


def adjudicate_answer_annotation(
    db: Session,
    answer_id: int,
    adjudicator_id: str,
    relevance: float,
    substance: float,
    supporting_detail: float,
    clarity: float,
    adjudication_notes: str,
) -> AnswerAnnotation:
    """
    Submits a final authoritative adjudication when two independent annotators disagree.
    """
    if not adjudication_notes or len(adjudication_notes.strip()) < 5:
        raise ValueError("Adjudication notes are required to resolve annotator disagreements.")

    validate_score_bounds(relevance, "relevance_score")
    validate_score_bounds(substance, "substance_score")
    validate_score_bounds(supporting_detail, "supporting_detail_score")
    validate_score_bounds(clarity, "clarity_score")

    answer = db.query(CandidateAnswer).filter(CandidateAnswer.id == answer_id).first()
    if not answer:
        raise ValueError(f"CandidateAnswer id={answer_id} not found.")

    overall = calculate_rubric_overall_score(
        substance=substance,
        relevance=relevance,
        supporting_detail=supporting_detail,
        clarity=clarity,
    )

    adjudicated_ann = AnswerAnnotation(
        answer_id=answer_id,
        annotator_id=adjudicator_id,
        relevance_score=relevance,
        substance_score=substance,
        supporting_detail_score=supporting_detail,
        clarity_score=clarity,
        overall_score=overall,
        justification=adjudication_notes.strip(),
        status="adjudicated",
        is_adjudicated=True,
        adjudicator_id=adjudicator_id,
        adjudication_notes=adjudication_notes.strip(),
        created_at=datetime.datetime.utcnow(),
        updated_at=datetime.datetime.utcnow(),
    )
    db.add(adjudicated_ann)
    db.flush()

    audit = AnnotationAuditLog(
        annotation_id=adjudicated_ann.id,
        annotator_id=adjudicator_id,
        action="adjudicate",
        previous_scores=None,
        new_scores=json.dumps({
            "relevance": relevance,
            "substance": substance,
            "supporting_detail": supporting_detail,
            "clarity": clarity,
            "overall": overall,
        }),
        revision_reason=f"Senior adjudication: {adjudication_notes.strip()}",
        timestamp=datetime.datetime.utcnow(),
    )
    db.add(audit)
    answer.status = "adjudicated"
    db.commit()
    db.refresh(adjudicated_ann)
    return adjudicated_ann


def flag_answer_unsuitable(
    db: Session,
    answer_id: int,
    annotator_id: str,
    unsuitable_reason: str,
    justification: str,
) -> AnswerAnnotation:
    """
    Marks an answer as unsuitable for annotation (e.g., unintelligible audio, off-topic, blank).
    """
    valid_reasons = {
        "unintelligible",
        "blank_response",
        "off_topic",
        "corrupted_audio",
        "plagiarism",
        "refusal_to_answer",
        "other",
    }
    if unsuitable_reason not in valid_reasons:
        raise ValueError(f"Invalid unsuitable_reason '{unsuitable_reason}'. Must be one of {sorted(valid_reasons)}.")

    return create_or_update_annotation(
        db=db,
        answer_id=answer_id,
        annotator_id=annotator_id,
        relevance=0.0,
        substance=0.0,
        supporting_detail=0.0,
        clarity=0.0,
        justification=justification,
        status="flagged_unsuitable",
        unsuitable_reason=unsuitable_reason,
        revision_reason=f"Flagged unsuitable: {unsuitable_reason}. {justification}",
    )


# --- 3. Duplicate Detection & Quality Checks ---

def normalize_text_tokens(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", str(text).casefold())
    return [t for t in cleaned.split() if len(t) > 1]


def jaccard_similarity(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = len(tokens_a & tokens_b)
    union = len(tokens_a | tokens_b)
    return intersection / union if union > 0 else 0.0


def build_duplicate_group_key(record: dict[str, Any]) -> str:
    """
    Builds a composite duplicate key for candidate answer deduplication.

    A candidate answer submission is considered a duplicate if and only if it represents
    the same participant submitting an identical transcript to the same interview question,
    under the same target role, experience level, and interview category.

    Identical transcripts submitted by different participants, or for different questions,
    roles, or experience levels, are legitimate distinct candidate records and are NEVER
    grouped or excluded as duplicates.

    Safety Rule for Missing/Unassigned Participant Identity:
    Two records lacking a confirmed participant identity (missing, None, or empty participant_id)
    must NEVER be assumed to come from the same candidate. Missing participant identities do NOT
    silently collapse into a shared empty-string identity. Each record with missing participant
    identity receives a unique non-colliding key so it remains an independent legitimate record.
    """
    raw_pid = record.get("participant_id")
    p_id = str(raw_pid).strip().lower() if raw_pid is not None else ""

    if not p_id or p_id in {"none", "null"}:
        # Generate an isolated non-colliding identity for this specific record
        rec_id = (
            record.get("answer_id")
            or record.get("id")
            or record.get("answer_uid")
            or id(record)
        )
        p_id = f"__unassigned_participant_{rec_id}__"

    # Question identity precedence rule:
    # 1. Authoritative Question ID: If valid question_id is provided, it is the primary entity key.
    # 2. Semantic Question Text: If question_id is missing/empty, normalized question_text is used.
    # 3. Unassigned Question Safety: If BOTH are missing, an isolated non-colliding key is assigned.
    raw_qid = record.get("question_id")
    q_id = str(raw_qid).strip().lower() if raw_qid is not None else ""
    if q_id in {"none", "null"}:
        q_id = ""

    q_tokens = normalize_text_tokens(record.get("question_text") or "")
    q_norm = " ".join(q_tokens)

    if q_id:
        q_identity = f"qid:{q_id}"
    elif q_norm:
        q_identity = f"qtext:{q_norm}"
    else:
        rec_id = (
            record.get("answer_id")
            or record.get("id")
            or record.get("answer_uid")
            or id(record)
        )
        q_identity = f"__unassigned_question_{rec_id}__"

    role = str(record.get("target_role") or "").strip().lower()
    exp = str(record.get("experience_level") or "").strip().lower()
    cat = str(record.get("interview_category") or "").strip().lower()

    t_tokens = normalize_text_tokens(record.get("transcript") or "")
    t_norm = " ".join(t_tokens)
    t_hash = hashlib.sha256(t_norm.encode("utf-8")).hexdigest()

    return f"{p_id}::{q_identity}::{role}::{exp}::{cat}::{t_hash}"


def detect_duplicates(records: list[dict[str, Any]], near_dup_threshold: float = 0.85) -> dict[str, Any]:
    """
    Detects exact duplicates using the composite submission identity key
    (participant, question, role, experience, category, transcript hash)
    and near duplicates (token Jaccard similarity >= threshold) within the same context.
    """
    exact_hashes: dict[str, list[Any]] = defaultdict(list)
    token_sets: list[tuple[Any, set[str], str]] = []

    for r in records:
        uid = r.get("answer_id") or r.get("id") or r.get("answer_uid")
        comp_key = build_duplicate_group_key(r)
        exact_hashes[comp_key].append(uid)

        ctx_prefix = comp_key.rsplit("::", 1)[0]
        tokens = normalize_text_tokens(r.get("transcript", ""))
        token_sets.append((uid, set(tokens), ctx_prefix))

    exact_duplicates = [uids for uids in exact_hashes.values() if len(uids) > 1]

    near_duplicates = []
    n = len(token_sets)
    for i in range(n):
        uid_i, set_i, ctx_i = token_sets[i]
        for j in range(i + 1, min(n, i + 50)): # Sliding window to keep comparison scalable
            uid_j, set_j, ctx_j = token_sets[j]
            # Near duplicate comparison applies within matching submission context (or empty context)
            if ctx_i and ctx_j and ctx_i != ctx_j:
                continue
            sim = jaccard_similarity(set_i, set_j)
            if near_dup_threshold <= sim < 1.0:
                near_duplicates.append({
                    "id_a": uid_i,
                    "id_b": uid_j,
                    "similarity": round(sim, 3),
                })

    return {
        "exact_duplicate_groups": exact_duplicates,
        "exact_duplicate_count": sum(len(g) - 1 for g in exact_duplicates),
        "near_duplicate_pairs": near_duplicates,
        "near_duplicate_count": len(near_duplicates),
    }


def deduplicate_dataset_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Identifies exact duplicate candidate answers using the composite submission identity key
    (participant, question, role, experience, category, transcript hash) and selects the
    canonical representative for each duplicate group.

    Canonical Selection Hierarchy:
    1. Status priority: 'adjudicated' (4) > 'fully_annotated' (3) > 'partially_annotated' (2) > 'pending_annotation' (1) > 'flagged_unsuitable' (0)
    2. Annotation count (submitted/adjudicated)
    3. Has overall_score
    4. Lowest internal ID (earliest record)
    """
    status_weights = {
        "adjudicated": 4,
        "fully_annotated": 3,
        "partially_annotated": 2,
        "pending_annotation": 1,
        "flagged_unsuitable": 0,
    }

    groups_by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        group_key = build_duplicate_group_key(r)
        groups_by_key[group_key].append(r)

    canonical_records = []
    duplicate_records = []
    duplicate_groups = []

    for group_key, group in groups_by_key.items():
        if len(group) == 1:
            canonical_records.append(group[0])
            continue

        def rank_record(rec: dict[str, Any]):
            st = rec.get("status", "pending_annotation")
            st_rank = status_weights.get(st, 0)
            ann_count = len(rec.get("annotations", []))
            has_score = 1 if rec.get("overall_score") is not None else 0
            raw_id = rec.get("id") or 999999
            if isinstance(raw_id, str) and raw_id.isdigit():
                raw_id = int(raw_id)
            elif not isinstance(raw_id, int):
                raw_id = 999999
            return (-st_rank, -ann_count, -has_score, raw_id)

        sorted_group = sorted(group, key=rank_record)
        canonical = sorted_group[0]
        duplicates = sorted_group[1:]

        canonical_records.append(canonical)
        duplicate_records.extend(duplicates)

        c_id = canonical.get("id") or canonical.get("answer_id") or canonical.get("answer_uid")
        d_ids = [d.get("id") or d.get("answer_id") or d.get("answer_uid") for d in duplicates]
        snippet = (canonical.get("transcript") or "")[:80] + "..."
        duplicate_groups.append({
            "canonical_id": c_id,
            "duplicate_ids": d_ids,
            "all_group_ids": [c_id] + d_ids,
            "canonical_status": canonical.get("status"),
            "canonical_annotation_count": len(canonical.get("annotations", [])),
            "transcript_snippet": snippet,
            "selection_reason": f"Retained canonical record {c_id} with status '{canonical.get('status')}' and {len(canonical.get('annotations', []))} annotations. Excluded {len(duplicates)} unannotated/redundant duplicate(s): {d_ids}.",
        })

    return {
        "canonical_records": canonical_records,
        "duplicate_records": duplicate_records,
        "duplicate_groups": duplicate_groups,
        "exact_duplicate_groups_count": len(duplicate_groups),
        "exact_duplicates_count": len(duplicate_records),
        "unique_records_count": len(canonical_records),
        "total_records_count": len(records),
    }


def resolve_authoritative_target_score(
    annotations: list[Any],
) -> dict[str, Any]:
    """
    Computes the authoritative target scores and status for candidate answers.

    Rules:
    1. Senior Adjudication Override: If any submitted annotation is marked as adjudicated
       (is_adjudicated=True or status='adjudicated'), the senior adjudicator's scores are
       authoritative and override all rater scores.
    2. Dimension-Average Aggregation: For two non-adjudicated annotations within approved tolerance
       (overall score delta <= 1.0), the dimension scores (substance, relevance, supporting_detail, clarity)
       are averaged across raters, and the rubric overall formula is applied.
    3. Disagreement: If two non-adjudicated annotations differ by delta > 1.0, the record has an
       unresolved disagreement (overall_score=None, status='disagreement_pending_adjudication').
    4. Single Rater: If exactly 1 annotation is submitted, its scores are used with status='partially_annotated'.
    5. None: If 0 annotations, all scores are None with status='pending_annotation'.
    """
    submitted = []
    for ann in annotations:
        if isinstance(ann, dict):
            st = ann.get("status", "")
            is_adj = ann.get("is_adjudicated", False)
            if st in {"submitted", "adjudicated"} or is_adj:
                submitted.append(ann)
        else:
            st = getattr(ann, "status", "")
            is_adj = getattr(ann, "is_adjudicated", False)
            if st in {"submitted", "adjudicated"} or is_adj:
                submitted.append(ann)

    if not submitted:
        return {
            "overall_score": None,
            "relevance_score": None,
            "substance_score": None,
            "supporting_detail_score": None,
            "clarity_score": None,
            "status": "pending_annotation",
            "is_adjudicated": False,
            "annotators": [],
        }

    # 1. Senior adjudication
    def check_is_adj(a):
        if isinstance(a, dict):
            return a.get("is_adjudicated", False) or a.get("status") == "adjudicated"
        return getattr(a, "is_adjudicated", False) or getattr(a, "status", "") == "adjudicated"

    adj = next((a for a in submitted if check_is_adj(a)), None)
    if adj:
        def get_f(a, k):
            return float(a.get(k)) if isinstance(a, dict) else float(getattr(a, k))
        return {
            "overall_score": get_f(adj, "overall_score"),
            "relevance_score": get_f(adj, "relevance_score"),
            "substance_score": get_f(adj, "substance_score"),
            "supporting_detail_score": get_f(adj, "supporting_detail_score"),
            "clarity_score": get_f(adj, "clarity_score"),
            "status": "adjudicated",
            "is_adjudicated": True,
            "annotators": [a.get("annotator_id") if isinstance(a, dict) else getattr(a, "annotator_id") for a in submitted],
        }

    # 2. Dual annotations
    def get_val(a, k):
        return float(a.get(k)) if isinstance(a, dict) else float(getattr(a, k))

    if len(submitted) >= 2:
        ovr_scores = [get_val(a, "overall_score") for a in submitted]
        delta = max(ovr_scores) - min(ovr_scores)
        if delta > 1.0:
            return {
                "overall_score": None,
                "relevance_score": None,
                "substance_score": None,
                "supporting_detail_score": None,
                "clarity_score": None,
                "status": "disagreement_pending_adjudication",
                "is_adjudicated": False,
                "annotators": [a.get("annotator_id") if isinstance(a, dict) else getattr(a, "annotator_id") for a in submitted],
            }

        rel = round(float(np.mean([get_val(a, "relevance_score") for a in submitted])), 2)
        sub = round(float(np.mean([get_val(a, "substance_score") for a in submitted])), 2)
        supp = round(float(np.mean([get_val(a, "supporting_detail_score") for a in submitted])), 2)
        clar = round(float(np.mean([get_val(a, "clarity_score") for a in submitted])), 2)
        ovr = calculate_rubric_overall_score(sub, rel, supp, clar)
        return {
            "overall_score": ovr,
            "relevance_score": rel,
            "substance_score": sub,
            "supporting_detail_score": supp,
            "clarity_score": clar,
            "status": "fully_annotated",
            "is_adjudicated": False,
            "annotators": [a.get("annotator_id") if isinstance(a, dict) else getattr(a, "annotator_id") for a in submitted],
        }

    # 3. Single annotation
    single = submitted[0]
    return {
        "overall_score": get_val(single, "overall_score"),
        "relevance_score": get_val(single, "relevance_score"),
        "substance_score": get_val(single, "substance_score"),
        "supporting_detail_score": get_val(single, "supporting_detail_score"),
        "clarity_score": get_val(single, "clarity_score"),
        "status": "partially_annotated",
        "is_adjudicated": False,
        "annotators": [single.get("annotator_id") if isinstance(single, dict) else getattr(single, "annotator_id")],
    }


def validate_dataset_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Validates dataset completeness, score bounds, and mathematical consistency.
    """
    errors: list[str] = []
    warnings: list[str] = []
    valid_count = 0
    invalid_count = 0

    required_fields = [
        "question_text",
        "target_role",
        "experience_level",
        "transcript",
    ]

    for idx, r in enumerate(records):
        uid = r.get("answer_id") or r.get("id") or f"row_{idx}"
        row_errors = []

        # Check required fields
        for field in required_fields:
            val = r.get(field)
            if val is None or (isinstance(val, str) and not val.strip()):
                row_errors.append(f"Row {uid}: Missing or empty required field '{field}'.")

        # Check score bounds
        for s_field in ["relevance_score", "substance_score", "supporting_detail_score", "clarity_score"]:
            s_val = r.get(s_field)
            if s_val is not None:
                if not isinstance(s_val, (int, float)) or s_val < 0.0 or s_val > 5.0:
                    row_errors.append(f"Row {uid}: {s_field}={s_val} outside valid range [0.0, 5.0].")

        # Check rubric consistency
        if all(r.get(f) is not None for f in ["substance_score", "relevance_score", "supporting_detail_score", "clarity_score"]):
            expected = calculate_rubric_overall_score(
                substance=float(r["substance_score"]),
                relevance=float(r["relevance_score"]),
                supporting_detail=float(r["supporting_detail_score"]),
                clarity=float(r["clarity_score"]),
            )
            actual = r.get("overall_score")
            if actual is not None and abs(float(actual) - expected) > 0.05:
                row_errors.append(
                    f"Row {uid}: overall_score {actual} does not match rubric calculation {expected}."
                )

        if row_errors:
            errors.extend(row_errors)
            invalid_count += 1
        else:
            valid_count += 1

    return {
        "is_valid": len(errors) == 0,
        "total_records": len(records),
        "valid_count": valid_count,
        "invalid_count": invalid_count,
        "errors": errors[:50], # Sample top 50
        "total_errors": len(errors),
        "warnings": warnings,
    }


# --- 4. Inter-Annotator Agreement ---

def compute_inter_annotator_agreement(annotations_by_answer: dict[Any, list[dict[str, Any]]]) -> dict[str, Any]:
    """
    Computes inter-annotator agreement metrics across answers evaluated by multiple raters.
    """
    dual_rated = {
        aid: anns for aid, anns in annotations_by_answer.items()
        if len(anns) >= 2 and all(a.get("status") in {"submitted", "adjudicated"} for a in anns)
    }

    if len(dual_rated) == 0:
        return {
            "status": "insufficient_data",
            "message": "Zero dual-annotated answers available. Multiple independent annotations per answer are required.",
            "dual_rated_count": 0,
            "overall_mae": None,
            "pearson_r": None,
            "disagreements": [],
        }

    overall_diffs = []
    substance_diffs = []
    relevance_diffs = []
    supporting_diffs = []
    clarity_diffs = []

    r1_scores = []
    r2_scores = []
    disagreements = []

    for aid, anns in dual_rated.items():
        ann1, ann2 = anns[0], anns[1]
        s1 = float(ann1.get("overall_score", 0.0))
        s2 = float(ann2.get("overall_score", 0.0))
        r1_scores.append(s1)
        r2_scores.append(s2)

        diff = abs(s1 - s2)
        overall_diffs.append(diff)
        substance_diffs.append(abs(float(ann1.get("substance_score", 0.0)) - float(ann2.get("substance_score", 0.0))))
        relevance_diffs.append(abs(float(ann1.get("relevance_score", 0.0)) - float(ann2.get("relevance_score", 0.0))))
        supporting_diffs.append(abs(float(ann1.get("supporting_detail_score", 0.0)) - float(ann2.get("supporting_detail_score", 0.0))))
        clarity_diffs.append(abs(float(ann1.get("clarity_score", 0.0)) - float(ann2.get("clarity_score", 0.0))))

        if diff > 1.0:
            disagreements.append({
                "answer_id": aid,
                "annotator_1": ann1.get("annotator_id"),
                "score_1": s1,
                "annotator_2": ann2.get("annotator_id"),
                "score_2": s2,
                "difference": round(diff, 2),
            })

    mae = float(np.mean(overall_diffs))
    pearson_r = float(np.corrcoef(r1_scores, r2_scores)[0, 1]) if len(r1_scores) >= 2 and np.std(r1_scores) > 0 and np.std(r2_scores) > 0 else None

    # Categorize agreement levels
    strong_pct = round(100.0 * sum(1 for d in overall_diffs if d <= 0.5) / len(overall_diffs), 1)
    moderate_pct = round(100.0 * sum(1 for d in overall_diffs if 0.5 < d <= 1.0) / len(overall_diffs), 1)
    disagree_pct = round(100.0 * sum(1 for d in overall_diffs if d > 1.0) / len(overall_diffs), 1)

    return {
        "status": "computed",
        "dual_rated_count": len(dual_rated),
        "overall_mae": round(mae, 3),
        "dimension_mae": {
            "substance": round(float(np.mean(substance_diffs)), 3),
            "relevance": round(float(np.mean(relevance_diffs)), 3),
            "supporting_detail": round(float(np.mean(supporting_diffs)), 3),
            "clarity": round(float(np.mean(clarity_diffs)), 3),
        },
        "pearson_r": round(pearson_r, 3) if pearson_r is not None else None,
        "agreement_distribution": {
            "strong_agreement_pct (<= 0.5 diff)": strong_pct,
            "moderate_agreement_pct (0.5 - 1.0 diff)": moderate_pct,
            "high_disagreement_pct (> 1.0 diff)": disagree_pct,
        },
        "disagreements_requiring_adjudication_count": len(disagreements),
        "disagreements": disagreements,
    }


# --- 5. Role-Aware Coverage Tracking ---

def get_canonical_roles_list() -> list[str]:
    """Retrieves the list of 107 canonical roles from question bank."""
    bank_path = _find_question_bank_path()
    if not bank_path:
        return []
    roles = set()
    with bank_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    r = json.loads(line).get("role")
                    if r:
                        roles.add(r)
                except Exception:
                    pass
    return sorted(list(roles))


def compute_role_coverage(records: list[dict[str, Any]], deduplicate: bool = True) -> dict[str, Any]:
    """
    Audits coverage across all 107 roles, 3 experience levels, categories, and score ranges.
    When deduplicate is True, exclusions are applied so coverage reflects strictly unique candidate answers.
    """
    if deduplicate and records:
        records = deduplicate_dataset_records(records)["canonical_records"]

    canonical_roles = get_canonical_roles_list()
    total_canonical = len(canonical_roles) or 107

    role_counts = Counter()
    exp_counts = Counter()
    cat_counts = Counter()
    diff_counts = Counter()
    quality_counts = Counter() # low (<2.5), mid (2.5-3.8), high (>3.8)

    for r in records:
        role = r.get("target_role", "Unknown")
        role_counts[role] += 1
        exp_counts[r.get("experience_level", "Unknown")] += 1
        cat_counts[r.get("interview_category", "Unknown")] += 1
        diff_counts[r.get("difficulty", "medium")] += 1

        score = r.get("overall_score")
        if score is not None:
            s_val = float(score)
            if s_val < 2.5:
                quality_counts["low (< 2.5)"] += 1
            elif s_val <= 3.8:
                quality_counts["medium (2.5 - 3.8)"] += 1
            else:
                quality_counts["high (> 3.8)"] += 1

    covered_roles = [r for r in canonical_roles if role_counts[r] > 0]
    covered_count = len(covered_roles)
    coverage_pct = round(100.0 * covered_count / total_canonical, 1)

    underrepresented_roles = [
        {"role": r, "count": role_counts[r]}
        for r in canonical_roles
        if role_counts[r] < 5
    ]
    well_represented_roles = [
        {"role": r, "count": role_counts[r]}
        for r in canonical_roles
        if role_counts[r] >= 5
    ]

    return {
        "total_canonical_roles": total_canonical,
        "covered_roles_count": covered_count,
        "coverage_percentage": coverage_pct,
        "well_represented_roles_count": len(well_represented_roles),
        "target_well_represented_roles": 86,
        "meets_role_distribution_target": len(well_represented_roles) >= 86,
        "experience_level_distribution": dict(exp_counts),
        "interview_category_distribution": dict(cat_counts),
        "difficulty_distribution": dict(diff_counts),
        "quality_range_distribution": dict(quality_counts),
        "top_covered_roles": role_counts.most_common(10),
        "underrepresented_roles_count": len(underrepresented_roles),
        "underrepresented_sample": underrepresented_roles[:15],
    }


# --- 6. Leakage-Free Splitting ---

def leakage_free_dataset_split(
    records: list[dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    near_dup_threshold: float = 0.85,
) -> dict[str, Any]:
    """
    Partitions records across Train, Validation, and Test ensuring:
    1. Candidate/Participant Separation: Zero candidate leakage. All answers from the same
       participant belong strictly to one split partition.
    2. Missing Participant Safety: Missing or null participant IDs receive isolated, unique
       identities and are never grouped into synthetic or shared participant sets.
    3. Cross-Participant Text Leakage Prevention: While identical or near-duplicate transcripts
       from different participants remain separate candidate records, they are clustered
       together into the SAME split partition to prevent data contamination across train, val, and test.
    4. Deterministic, Reproducible Splitting: Seeded cluster partitioning.
    """
    if not records:
        return {
            "train": [],
            "val": [],
            "test": [],
            "counts": {"train": 0, "val": 0, "test": 0, "total": 0},
            "clusters_count": 0,
            "cluster_sizes": [],
            "is_evaluable": False,
            "evaluation_status": "NOT_EVALUABLE",
            "evaluation_reason": "No records provided.",
            "leakage_audit": {"error": "Empty records.", "total_candidate_leakage": 0, "total_text_leakage": 0},
        }

    n = len(records)

    # 1. Resolve normalized participant IDs (isolated unique identity for missing IDs)
    cand_ids: list[str] = []
    for idx, r in enumerate(records):
        raw_pid = r.get("participant_id")
        p_id = str(raw_pid).strip().lower() if raw_pid is not None else ""
        if not p_id or p_id in {"none", "null"}:
            rec_id = r.get("answer_id") or r.get("id") or r.get("answer_uid") or idx
            p_id = f"__unassigned_participant_{rec_id}__"
        cand_ids.append(p_id)

    # 2. Precompute normalized transcripts and token sets
    norm_transcripts: list[str] = []
    token_sets: list[set[str]] = []
    for r in records:
        tokens = normalize_text_tokens(r.get("transcript") or "")
        token_sets.append(set(tokens))
        norm_transcripts.append(" ".join(tokens))

    # 3. Disjoint-Set Union (DSU) clustering for candidate and transcript linkage
    parent = list(range(n))

    def find(i: int) -> int:
        path = []
        while parent[i] != i:
            path.append(i)
            i = parent[i]
        for node in path:
            parent[node] = i
        return i

    def union(i: int, j: int) -> None:
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    # 3a. Connect records sharing the same participant ID
    pid_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, p_id in enumerate(cand_ids):
        pid_to_indices[p_id].append(idx)
    for indices in pid_to_indices.values():
        for k in range(1, len(indices)):
            union(indices[0], indices[k])

    # 3b. Connect records sharing exact identical normalized transcript
    transcript_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, t_str in enumerate(norm_transcripts):
        if t_str:
            transcript_to_indices[t_str].append(idx)
    for indices in transcript_to_indices.values():
        for k in range(1, len(indices)):
            union(indices[0], indices[k])

    # 3c. Connect records sharing near-duplicate transcript (Jaccard similarity >= threshold)
    for i in range(n):
        set_i = token_sets[i]
        if not set_i:
            continue
        for j in range(i + 1, n):
            set_j = token_sets[j]
            if not set_j:
                continue
            if find(i) == find(j):
                continue
            sim = jaccard_similarity(set_i, set_j)
            if sim >= near_dup_threshold:
                union(i, j)

    # 4. Group records into atomic connected clusters
    clusters_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for idx in range(n):
        root = find(idx)
        clusters_map[root].append(records[idx])

    clusters = list(clusters_map.values())
    n_clusters = len(clusters)

    # 5. Partition clusters across Train, Val, and Test
    rng = np.random.default_rng(random_seed)
    cluster_indices = list(range(n_clusters))
    rng.shuffle(cluster_indices)
    shuffled_clusters = [clusters[i] for i in cluster_indices]

    if n_clusters == 1:
        train_clusters = shuffled_clusters
        val_clusters = []
        test_clusters = []
    elif n_clusters == 2:
        if test_ratio > 0 and val_ratio == 0:
            train_clusters = [shuffled_clusters[0]]
            val_clusters = []
            test_clusters = [shuffled_clusters[1]]
        else:
            train_clusters = [shuffled_clusters[0]]
            val_clusters = [shuffled_clusters[1]]
            test_clusters = []
    else:
        n_train = int(round(n_clusters * train_ratio))
        n_train = max(1, min(n_train, n_clusters - 2 if (val_ratio > 0 and test_ratio > 0) else n_clusters - 1))
        remaining = n_clusters - n_train
        if test_ratio > 0 and val_ratio > 0:
            val_prop = val_ratio / (val_ratio + test_ratio)
            n_val = int(round(remaining * val_prop))
            n_val = max(1, min(n_val, remaining - 1))
        elif val_ratio > 0:
            n_val = remaining
        else:
            n_val = 0

        train_clusters = shuffled_clusters[:n_train]
        val_clusters = shuffled_clusters[n_train:n_train + n_val]
        test_clusters = shuffled_clusters[n_train + n_val:]

    train_records = [r for c in train_clusters for r in c]
    val_records = [r for c in val_clusters for r in c]
    test_records = [r for c in test_clusters for r in c]

    # 6. Comprehensive Leakage Audit
    def _extract_cands(recs: list[dict[str, Any]]) -> set[str]:
        res = set()
        for idx, r in enumerate(recs):
            raw_pid = r.get("participant_id")
            p_id = str(raw_pid).strip().lower() if raw_pid is not None else ""
            if not p_id or p_id in {"none", "null"}:
                rec_id = r.get("answer_id") or r.get("id") or r.get("answer_uid") or idx
                p_id = f"__unassigned_participant_{rec_id}__"
            res.add(p_id)
        return res

    def _extract_texts(recs: list[dict[str, Any]]) -> set[str]:
        return set(" ".join(normalize_text_tokens(r.get("transcript") or "")) for r in recs if r.get("transcript"))

    def _count_near_dups(recs_a: list[dict[str, Any]], recs_b: list[dict[str, Any]]) -> int:
        toks_a = [set(normalize_text_tokens(r.get("transcript") or "")) for r in recs_a if r.get("transcript")]
        toks_b = [set(normalize_text_tokens(r.get("transcript") or "")) for r in recs_b if r.get("transcript")]
        count = 0
        for ta in toks_a:
            if not ta:
                continue
            for tb in toks_b:
                if not tb:
                    continue
                if near_dup_threshold <= jaccard_similarity(ta, tb) < 1.0:
                    count += 1
        return count

    train_cands = _extract_cands(train_records)
    val_cands = _extract_cands(val_records)
    test_cands = _extract_cands(test_records)

    cand_leak_tv = len(train_cands & val_cands)
    cand_leak_tt = len(train_cands & test_cands)
    cand_leak_vt = len(val_cands & test_cands)

    train_texts = _extract_texts(train_records)
    val_texts = _extract_texts(val_records)
    test_texts = _extract_texts(test_records)

    exact_leak_tv = len(train_texts & val_texts)
    exact_leak_tt = len(train_texts & test_texts)
    exact_leak_vt = len(val_texts & test_texts)

    near_leak_tv = _count_near_dups(train_records, val_records)
    near_leak_tt = _count_near_dups(train_records, test_records)
    near_leak_vt = _count_near_dups(val_records, test_records)

    train_qs = set(r.get("question_id") or r.get("question_text") for r in train_records)
    test_qs = set(r.get("question_id") or r.get("question_text") for r in test_records)
    q_overlap_tt = len(train_qs & test_qs)

    total_cand_leak = cand_leak_tv + cand_leak_tt + cand_leak_vt
    total_exact_leak = exact_leak_tv + exact_leak_tt + exact_leak_vt
    total_near_leak = near_leak_tv + near_leak_tt + near_leak_vt
    total_text_leak = total_exact_leak + total_near_leak

    cluster_sizes = [len(c) for c in clusters]
    is_evaluable = bool(len(test_records) > 0 and n_clusters >= 3)
    evaluation_status = "EVALUABLE" if is_evaluable else "NOT_EVALUABLE"
    evaluation_reason = (
        "Dataset split satisfies train, validation, and test partition requirements."
        if is_evaluable
        else f"Insufficient independent clusters ({n_clusters}) or empty test partition (test count = {len(test_records)}). Model evaluation is blocked."
    )

    return {
        "train": train_records,
        "val": val_records,
        "test": test_records,
        "counts": {
            "train": len(train_records),
            "val": len(val_records),
            "test": len(test_records),
            "total": len(records),
        },
        "clusters_count": n_clusters,
        "cluster_sizes": cluster_sizes,
        "is_evaluable": is_evaluable,
        "evaluation_status": evaluation_status,
        "evaluation_reason": evaluation_reason,
        "leakage_audit": {
            "candidate_leakage_train_val": cand_leak_tv,
            "candidate_leakage_train_test": cand_leak_tt,
            "candidate_leakage_val_test": cand_leak_vt,
            "total_candidate_leakage": total_cand_leak,
            "exact_text_leakage_train_val": exact_leak_tv,
            "exact_text_leakage_train_test": exact_leak_tt,
            "exact_text_leakage_val_test": exact_leak_vt,
            "total_exact_text_leakage": total_exact_leak,
            "near_duplicate_leakage_train_val": near_leak_tv,
            "near_duplicate_leakage_train_test": near_leak_tt,
            "near_duplicate_leakage_val_test": near_leak_vt,
            "total_near_duplicate_leakage": total_near_leak,
            "total_text_leakage": total_text_leak,
            "question_overlap_train_test": q_overlap_tt,
        },
    }


# --- 7. Training Readiness Checker ---

def check_training_readiness(
    records: list[dict[str, Any]],
    agreement_data: Optional[dict[str, Any]] = None,
    coverage_data: Optional[dict[str, Any]] = None,
    deduplicate: bool = True,
) -> dict[str, Any]:
    """
    Evaluates dataset readiness for Random Forest retraining based on empirical criteria.
    Never invents readiness or claims readiness without legitimate human labels.
    Excludes duplicate records so training readiness reflects strictly unique candidate answers.
    """
    total_answers = len(records)
    if deduplicate and records:
        dedup_info = deduplicate_dataset_records(records)
        canonical_records = dedup_info["canonical_records"]
        duplicate_records = dedup_info["duplicate_records"]
        duplicate_groups = dedup_info["duplicate_groups"]
    else:
        canonical_records = records
        duplicate_records = []
        duplicate_groups = []

    usable_answers = [
        r for r in canonical_records
        if r.get("overall_score") is not None and r.get("status") in {"submitted", "adjudicated", "fully_annotated"}
    ]
    usable_count = len(usable_answers)

    if not coverage_data:
        coverage_data = compute_role_coverage(canonical_records, deduplicate=False)

    if not agreement_data:
        # group annotations by answer id for canonical records
        anns_by_ans: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for r in canonical_records:
            aid = r.get("answer_id") or r.get("id")
            if r.get("annotations"):
                anns_by_ans[aid].extend(r["annotations"])
            elif r.get("overall_score") is not None:
                anns_by_ans[aid].append(r)
        agreement_data = compute_inter_annotator_agreement(anns_by_ans)

    unique_questions = len(set(r.get("question_id") or r.get("question_text") for r in canonical_records))
    unique_roles = coverage_data.get("covered_roles_count", 0)
    coverage_pct = coverage_data.get("coverage_percentage", 0.0)

    fully_annotated = sum(1 for r in canonical_records if r.get("status") in {"fully_annotated", "adjudicated"})
    awaiting_annotation = sum(1 for r in canonical_records if r.get("status") in {"pending_annotation", "partially_annotated"})
    awaiting_adjudication = sum(1 for r in canonical_records if r.get("status") == "disagreement_pending_adjudication")
    flagged_unsuitable = sum(1 for r in canonical_records if r.get("status") == "flagged_unsuitable")
    unique_participants = len(set(r.get("participant_id") for r in canonical_records if r.get("participant_id")))

    score_values = [float(r["overall_score"]) for r in usable_answers if r.get("overall_score") is not None]

    score_stats = {}
    if score_values:
        score_stats = {
            "mean": round(float(np.mean(score_values)), 2),
            "std": round(float(np.std(score_values)), 2),
            "min": round(float(np.min(score_values)), 2),
            "p25": round(float(np.percentile(score_values, 25)), 2),
            "median": round(float(np.median(score_values)), 2),
            "p75": round(float(np.percentile(score_values, 75)), 2),
            "max": round(float(np.max(score_values)), 2),
        }

    limitations = []
    recommendations = []

    preliminary_threshold = 200
    robust_threshold = 1000
    preliminary_deficit = max(0, preliminary_threshold - usable_count)
    robust_deficit = max(0, robust_threshold - usable_count)

    target_well_represented_roles = 86
    well_represented_roles_count = coverage_data.get("well_represented_roles_count", 0)
    role_distribution_deficit = max(0, target_well_represented_roles - well_represented_roles_count)

    limitations = []
    recommendations = []

    # Blocker 1: Preliminary sample volume deficit
    if preliminary_deficit > 0:
        limitations.append(
            f"Preliminary exploration sample deficit: {preliminary_deficit} additional unique usable human-annotated "
            f"answers needed (current: {usable_count}, preliminary exploration threshold: {preliminary_threshold}; "
            f"robust production benchmark threshold: {robust_threshold}, robust deficit: {robust_deficit})."
        )
        recommendations.append(
            f"Collect and annotate at least {preliminary_deficit} more unique candidate answers to unlock preliminary exploration."
        )
    elif robust_deficit > 0:
        limitations.append(
            f"Robust benchmark sample deficit: {robust_deficit} additional unique usable human-annotated answers needed "
            f"to reach the robust production threshold of {robust_threshold} (current: {usable_count})."
        )
        recommendations.append(
            f"Scale collection and multi-annotator evaluation to eliminate the {robust_deficit} answer deficit for full production certification."
        )

    # Blocker 2: Independent Role Coverage Requirement (at least 86 of 107 roles with >= 5 answers each)
    if well_represented_roles_count < target_well_represented_roles:
        limitations.append(
            f"Role coverage distribution unmet: only {well_represented_roles_count} of 107 canonical roles meet the "
            f"target distribution of >= 5 candidate answers (target: at least {target_well_represented_roles} roles; "
            f"deficit: {role_distribution_deficit} roles; currently {unique_roles} total roles covered, coverage: {coverage_pct}%)."
        )
        recommendations.append(
            f"Direct collection campaigns toward the {coverage_data.get('underrepresented_roles_count', 107)} underrepresented roles "
            f"to achieve >= 5 answers across at least {target_well_represented_roles} roles."
        )

    # Blocker 3: Adjudication status
    unadjudicated = agreement_data.get("disagreements_requiring_adjudication_count", 0)
    if unadjudicated > 0:
        limitations.append(f"Adjudication blocker: {unadjudicated} dual-annotated answers have score differences > 1.0 that require senior adjudication.")
        recommendations.append("Resolve all pending adjudications before generating final training split files.")

    # Blocker 4: Inter-annotator agreement
    overall_mae = agreement_data.get("overall_mae")
    if overall_mae is not None and overall_mae > 0.60:
        limitations.append(f"High inter-annotator disagreement: MAE={overall_mae} exceeds recommended threshold 0.60.")
        recommendations.append("Conduct annotator calibration workshops using standardized rubric anchor examples.")

    # Status determination
    if usable_count >= robust_threshold and well_represented_roles_count >= target_well_represented_roles and unadjudicated == 0 and (overall_mae is None or overall_mae <= 0.60):
        status = "PRODUCTION_TRAINING_APPROVED"
        is_ready = True
    elif usable_count >= preliminary_threshold and unique_roles >= 25 and unadjudicated == 0:
        status = "READY_FOR_BENCHMARK_EXPLORATION"
        is_ready = False
    else:
        status = "TRAINING_BLOCKED_PENDING_DATA_COLLECTION"
        is_ready = False

    return {
        "status": status,
        "is_ready_for_production_training": is_ready,
        "infrastructure_status": "operational",
        "pipeline_version": "v1.0.0",
        "preliminary_threshold": preliminary_threshold,
        "preliminary_sample_deficit": preliminary_deficit,
        "robust_threshold": robust_threshold,
        "robust_sample_deficit": robust_deficit,
        "roles_meeting_distribution_count": well_represented_roles_count,
        "roles_meeting_distribution_target": target_well_represented_roles,
        "roles_distribution_deficit": role_distribution_deficit,
        "total_collected_answers": total_answers,
        "unique_candidate_answers": len(canonical_records),
        "duplicate_answers_count": len(duplicate_records),
        "usable_labelled_answers": usable_count,
        "fully_annotated_answers": fully_annotated,
        "awaiting_annotation_answers": awaiting_annotation,
        "awaiting_adjudication_answers": awaiting_adjudication,
        "flagged_unsuitable_answers": flagged_unsuitable,
        "unique_participants_count": unique_participants,
        "unique_questions_count": unique_questions,
        "unique_roles_count": unique_roles,
        "total_canonical_roles": coverage_data.get("total_canonical_roles", 107),
        "role_coverage_percentage": coverage_pct,
        "score_distribution": score_stats,
        "awaiting_annotation_answers": awaiting_annotation,
        "awaiting_adjudication_answers": awaiting_adjudication,
        "flagged_unsuitable_answers": flagged_unsuitable,
        "unique_participants_count": unique_participants,
        "unique_questions_count": unique_questions,
        "unique_roles_count": unique_roles,
        "total_canonical_roles": coverage_data.get("total_canonical_roles", 107),
        "role_coverage_percentage": coverage_pct,
        "score_distribution": score_stats,
        "agreement_metrics": {
            "overall_mae": agreement_data.get("overall_mae"),
            "pearson_r": agreement_data.get("pearson_r"),
            "pending_adjudications": unadjudicated,
            "dual_rated_count": agreement_data.get("dual_rated_count", 0),
        },
        "duplicate_audit": {
            "duplicate_groups_count": len(duplicate_groups),
            "excluded_duplicate_count": len(duplicate_records),
            "excluded_duplicate_ids": [d.get("id") or d.get("answer_id") or d.get("answer_uid") for d in duplicate_records],
            "canonical_retained_ids": [g["canonical_id"] for g in duplicate_groups],
            "groups": duplicate_groups,
        },
        "limitations": limitations,
        "recommendations": recommendations,
    }


# --- 8. Reproducible Dataset Export ---

def export_annotated_dataset_bundle(
    db: Session,
    output_dir: Path,
    version: str = "v1.0",
) -> dict[str, Any]:
    """
    Exports clean, validated, split dataset files into data/annotations/ with SHA256 provenance manifest.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Fetch all candidate answers with annotations
    db_answers = db.query(CandidateAnswer).all()
    records = []

    for a in db_answers:
        # Check candidate answer status for unsuitability or pending adjudication
        if a.status in {"flagged_unsuitable", "disagreement_pending_adjudication"}:
            continue

        anns = db.query(AnswerAnnotation).filter(AnswerAnnotation.answer_id == a.id).all()
        # Any annotation flagged unsuitable marks the candidate response unsuitable for training
        if any(getattr(ann, "status", "") == "flagged_unsuitable" for ann in anns):
            continue

        score_info = resolve_authoritative_target_score(anns)

        # Exclude unadjudicated disagreements or unsuitable status from score resolution
        if score_info.get("status") in {"flagged_unsuitable", "disagreement_pending_adjudication"}:
            continue

        # Training exports strictly require an authoritative overall score and valid status
        if score_info["overall_score"] is None or score_info["status"] not in {"fully_annotated", "adjudicated"}:
            continue

        records.append({
            "answer_id": a.answer_uid,
            "participant_id": str(a.participant_id),
            "question_id": a.question_id,
            "question_text": a.question_text,
            "target_role": a.target_role,
            "experience_level": a.experience_level,
            "interview_category": a.interview_category,
            "difficulty": a.difficulty,
            "transcript": a.transcript,
            "duration_seconds": a.duration_seconds,
            "relevance_score": score_info["relevance_score"],
            "substance_score": score_info["substance_score"],
            "supporting_detail_score": score_info["supporting_detail_score"],
            "clarity_score": score_info["clarity_score"],
            "overall_score": score_info["overall_score"],
            "annotation_status": score_info["status"],
            "annotators": score_info["annotators"],
            "source": a.source,
            "consent_version": a.consent_version,
            "created_at": a.created_at.isoformat() if a.created_at else None,
        })

    # Deduplicate before splitting and exporting so duplicates are strictly excluded
    dedup_info = deduplicate_dataset_records(records)
    canonical_records = dedup_info["canonical_records"]
    duplicate_records = dedup_info["duplicate_records"]

    # Perform leakage-free split
    split_res = leakage_free_dataset_split(canonical_records)

    jsonl_filename = f"candidate_answers_{version}.jsonl"
    jsonl_path = output_dir / jsonl_filename
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in canonical_records:
            f.write(json.dumps(r) + "\n")

    # Write manifest
    h = hashlib.sha256()
    with jsonl_path.open("rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    checksum = h.hexdigest()

    manifest = {
        "dataset_name": "human_labelled_candidate_answer_dataset",
        "dataset_version": version,
        "created_at": datetime.datetime.utcnow().isoformat(),
        "total_records": len(canonical_records),
        "raw_ingested_records_count": len(records),
        "duplicates_excluded_count": len(duplicate_records),
        "excluded_duplicate_ids": [d.get("answer_id") or d.get("id") for d in duplicate_records],
        "sha256_checksum": checksum,
        "train_count": len(split_res["train"]),
        "val_count": len(split_res["val"]),
        "test_count": len(split_res["test"]),
        "is_evaluable": split_res.get("is_evaluable", False),
        "evaluation_status": split_res.get("evaluation_status", "NOT_EVALUABLE"),
        "evaluation_reason": split_res.get("evaluation_reason", ""),
        "clusters_count": split_res.get("clusters_count", 0),
        "cluster_sizes": split_res.get("cluster_sizes", []),
        "rubric_weights": RUBRIC_WEIGHTS,
        "leakage_audit": split_res.get("leakage_audit", {}),
    }

    manifest_path = output_dir / f"dataset_manifest_{version}.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return {
        "dataset_version": version,
        "records_exported": len(canonical_records),
        "raw_records_evaluated": len(records),
        "duplicates_excluded_count": len(duplicate_records),
        "jsonl_path": str(jsonl_path),
        "manifest_path": str(manifest_path),
        "sha256": checksum,
        "split_counts": split_res.get("counts", {}),
        "is_evaluable": split_res.get("is_evaluable", False),
        "evaluation_status": split_res.get("evaluation_status", "NOT_EVALUABLE"),
    }

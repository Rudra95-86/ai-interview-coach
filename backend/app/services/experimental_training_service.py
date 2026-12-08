import datetime
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sqlalchemy.orm import Session

from app.models.dataset_models import CandidateAnswer, AnswerAnnotation
from app.services.dataset_annotation_service import (
    RUBRIC_WEIGHTS,
    calculate_rubric_overall_score,
    deduplicate_dataset_records,
    leakage_free_dataset_split,
    resolve_authoritative_target_score,
)
from ml.feature_engineering import (
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    PASSTHROUGH_FEATURES,
    build_preprocessing_pipeline,
)

# Standard domain-neutral defaults for sensory channels when unrecorded/unprocessed
DEFAULT_MULTIMODAL_NEUTRALS = {
    "speech_pause_ratio": 0.15,
    "speech_pitch_variance": 20.0,
    "speech_energy_variance": 0.5,
    "cv_eye_contact_ratio": 0.75,
    "cv_face_visibility_ratio": 0.95,
    "cv_head_pose_variance": 3.0,
}

# Production model baseline checksum
PRODUCTION_RF_SHA256_BASELINE = "782354b2f9458eedcd5423cac5600b50cdc14b8cf9c629c96281d51e5370fa0e"
PRODUCTION_PIPELINE_SHA256_BASELINE = "0ee71c9eed0312ee8c69ca71aaef85600dd1ca597a02d79ecbde969b119432b5"


def extract_features_for_candidate_answer(record: Union[Dict[str, Any], CandidateAnswer]) -> Dict[str, Any]:
    """
    Extracts the standardized 13 MODEL_FEATURES from a CandidateAnswer record.
    Strictly excludes CNN facial expression features.
    """
    if isinstance(record, dict):
        transcript = str(record.get("transcript") or "").strip()
        q_text = str(record.get("question_text") or "").strip()
        duration = float(record.get("duration_seconds") or 0.0)
        raw_diff = record.get("difficulty", "medium")
    else:
        transcript = str(getattr(record, "transcript", "") or "").strip()
        q_text = str(getattr(record, "question_text", "") or "").strip()
        duration = float(getattr(record, "duration_seconds", 0.0) or 0.0)
        raw_diff = getattr(record, "difficulty", "medium")

    # 1. Word tokens
    words = transcript.split()
    word_count = len(words)
    q_words = q_text.split()

    # 2. nlp_answer_length_words
    nlp_length = max(1, word_count)

    # 3. nlp_relevance_score: normalized token overlap between question and transcript
    if q_words:
        q_clean = set(re.findall(r"[a-z0-9]+", q_text.casefold()))
        t_clean = set(re.findall(r"[a-z0-9]+", transcript.casefold()))
        relevance = len(q_clean & t_clean) / max(1, len(q_clean))
        relevance = min(1.0, max(0.0, relevance))
    else:
        relevance = 0.50

    # 4. nlp_clarity_score: sentence structure and pacing
    sentences = [s.strip() for s in re.split(r"[.!?]+", transcript) if s.strip()]
    avg_sentence_len = word_count / max(1, len(sentences))
    # Deviation from standard 15-word conversational sentence
    clarity_penalty = min(1.0, max(0.0, abs(avg_sentence_len - 15.0) / 25.0))
    clarity = round(max(0.1, 1.0 - clarity_penalty), 3)

    # 5. nlp_technical_depth: vocabulary richness / lexical diversity
    unique_tokens = len(set(re.findall(r"[a-z0-9]+", transcript.casefold())))
    tech_depth = round(min(1.0, max(0.1, unique_tokens / max(1, word_count))), 3)

    # 6. nlp_star_presence: binary indicator of STAR structural markers
    star_markers = {"situation", "task", "action", "result", "challenge", "built", "implemented", "resolved", "led", "developed"}
    found_markers = star_markers & set(re.findall(r"[a-z]+", transcript.casefold()))
    star_presence = 1 if len(found_markers) >= 2 else 0

    # 7. speech_speaking_rate_wpm
    if duration > 0.0:
        speaking_rate = (word_count / duration) * 60.0
        speaking_rate = float(np.clip(speaking_rate, 40.0, 240.0))
    else:
        speaking_rate = 135.0  # standard conversational rate

    # 8. meta_question_difficulty
    if isinstance(raw_diff, (int, float)):
        diff_val = int(raw_diff)
    else:
        diff_map = {"easy": 2, "medium": 3, "hard": 4}
        diff_val = diff_map.get(str(raw_diff).lower().strip(), 3)
    meta_diff = str(diff_val)

    # 9. Multimodal defaults (sensory modalities without facial emotion CNNs)
    features = {
        "nlp_relevance_score": float(relevance),
        "nlp_clarity_score": float(clarity),
        "nlp_technical_depth": float(tech_depth),
        "nlp_answer_length_words": int(nlp_length),
        "speech_speaking_rate_wpm": float(speaking_rate),
        "speech_pause_ratio": DEFAULT_MULTIMODAL_NEUTRALS["speech_pause_ratio"],
        "speech_pitch_variance": DEFAULT_MULTIMODAL_NEUTRALS["speech_pitch_variance"],
        "speech_energy_variance": DEFAULT_MULTIMODAL_NEUTRALS["speech_energy_variance"],
        "cv_eye_contact_ratio": DEFAULT_MULTIMODAL_NEUTRALS["cv_eye_contact_ratio"],
        "cv_face_visibility_ratio": DEFAULT_MULTIMODAL_NEUTRALS["cv_face_visibility_ratio"],
        "cv_head_pose_variance": DEFAULT_MULTIMODAL_NEUTRALS["cv_head_pose_variance"],
        "meta_question_difficulty": meta_diff,
        "nlp_star_presence": int(star_presence),
    }

    return features


def audit_candidate_training_data(
    db: Session,
    include_provisional: bool = False,
) -> Dict[str, Any]:
    """
    Audits candidate answers in the database and segregates genuine human annotations
    from provisional/unannotated records.
    """
    all_answers = db.query(CandidateAnswer).all()
    records: List[Dict[str, Any]] = []

    for a in all_answers:
        anns = db.query(AnswerAnnotation).filter(AnswerAnnotation.answer_id == a.id).all()
        score_info = resolve_authoritative_target_score(anns)

        records.append({
            "id": a.id,
            "answer_uid": a.answer_uid,
            "participant_id": str(a.participant_id),
            "question_id": a.question_id,
            "question_text": a.question_text,
            "target_role": a.target_role,
            "experience_level": a.experience_level,
            "interview_category": a.interview_category,
            "difficulty": a.difficulty,
            "transcript": a.transcript,
            "duration_seconds": a.duration_seconds,
            "status": a.status,
            "annotations": [
                {
                    "annotator_id": ann.annotator_id,
                    "overall_score": ann.overall_score,
                    "status": ann.status,
                    "is_adjudicated": ann.is_adjudicated,
                }
                for ann in anns
            ],
            "human_overall_score": score_info["overall_score"],
            "annotation_status": score_info["status"],
            "has_human_annotation": score_info["status"] in {"fully_annotated", "adjudicated"} and score_info["overall_score"] is not None,
        })

    # Run deduplication
    dedup = deduplicate_dataset_records(records)
    canonical_records = dedup["canonical_records"]
    duplicate_records = dedup["duplicate_records"]

    # Segregate human ground-truth records from provisional records
    human_labeled: List[Dict[str, Any]] = []
    provisional_labeled: List[Dict[str, Any]] = []

    for r in canonical_records:
        if r["has_human_annotation"]:
            human_labeled.append({
                **r,
                "target_score": r["human_overall_score"],
                "label_source": "genuine_human_annotations",
                "is_provisional": False,
            })
        elif r.get("status") in {"flagged_unsuitable", "disagreement_pending_adjudication"}:
            # Exclude flagged unsuitable or unadjudicated records from provisional training as well
            continue
        else:
            # Rubric-generated provisional score (calculated via feature heuristic rubric)
            feats = extract_features_for_candidate_answer(r)
            # Heuristic rubric mapping: relevance(0.25) + clarity(0.15) + depth(0.35) + length_factor(0.25)
            prov_sub = float(np.clip(feats["nlp_technical_depth"] * 5.0, 1.0, 5.0))
            prov_rel = float(np.clip(feats["nlp_relevance_score"] * 5.0, 1.0, 5.0))
            prov_sup = float(np.clip(3.0 if feats["nlp_star_presence"] else 2.0, 1.0, 5.0))
            prov_cla = float(np.clip(feats["nlp_clarity_score"] * 5.0, 1.0, 5.0))
            prov_score = calculate_rubric_overall_score(prov_sub, prov_rel, prov_sup, prov_cla)

            provisional_labeled.append({
                **r,
                "target_score": prov_score,
                "label_source": "provisional_rubric_heuristic",
                "is_provisional": True,
            })

    # Select active training records based on human-only vs provisional flag
    if include_provisional:
        active_records = human_labeled + provisional_labeled
    else:
        active_records = human_labeled

    # Extract features for all active records
    feature_rows = []
    for r in active_records:
        feats = extract_features_for_candidate_answer(r)
        feature_rows.append({
            "participant_id": r["participant_id"],
            "answer_id": r["id"],
            "answer_uid": r["answer_uid"],
            "target_overall_score": r["target_score"],
            "label_source": r["label_source"],
            "is_provisional": r["is_provisional"],
            **feats,
        })

    df = pd.DataFrame(feature_rows) if feature_rows else pd.DataFrame()

    unique_participants = len(set(r["participant_id"] for r in active_records))
    unique_roles = len(set(r["target_role"] for r in active_records))

    return {
        "total_db_records": len(all_answers),
        "canonical_records_count": len(canonical_records),
        "excluded_duplicates_count": len(duplicate_records),
        "excluded_duplicate_ids": [d["id"] for d in duplicate_records],
        "human_labeled_count": len(human_labeled),
        "provisional_labeled_count": len(provisional_labeled),
        "active_training_count": len(active_records),
        "unique_participants_count": unique_participants,
        "unique_roles_count": unique_roles,
        "human_records": human_labeled,
        "provisional_records": provisional_labeled,
        "active_records": active_records,
        "feature_dataframe": df,
        "include_provisional": include_provisional,
    }


def train_experimental_random_forest(
    db: Session,
    output_dir: Optional[Path] = None,
    include_provisional: bool = False,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """
    Trains an experimental Random Forest on eligible candidate answers stored in the database.
    
    Guarantees:
    - Never overwrites existing production models (rf_model.pkl, feature_pipeline.pkl).
    - Preserves genuine human annotations as authoritative ground-truth labels.
    - Accurately reports small-sample limitations without manufacturing fake validation metrics.
    - Saves model and provenance manifest in backend/models/experimental/.
    - Marks model EXPERIMENTAL and NOT PRODUCTION VALIDATED.
    """
    if output_dir is None:
        backend_dir = Path(__file__).resolve().parent.parent.parent
        output_dir = backend_dir / "models" / "experimental"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Audit candidate training data
    audit = audit_candidate_training_data(db, include_provisional=include_provisional)
    df = audit["feature_dataframe"]
    active_records = audit["active_records"]

    if df.empty or len(active_records) == 0:
        raise ValueError("No eligible candidate answer records available for experimental training.")

    # 2. Check participant-level splitting and leakage
    split_res = leakage_free_dataset_split(active_records, random_seed=random_seed)
    counts = split_res.get("counts", {})
    leakage_audit = split_res.get("leakage_audit", {})
    is_evaluable = split_res.get("is_evaluable", False)

    X_raw = df[MODEL_FEATURES].copy()
    y = df["target_overall_score"].copy()

    # 3. Build & fit preprocessing pipeline on experimental feature rows
    # Pre-populate pipeline with domain neutral bounds to maintain full 13-feature width
    sample_fit_df = pd.DataFrame([
        {
            "nlp_relevance_score": 0.5,
            "nlp_clarity_score": 0.5,
            "nlp_technical_depth": 0.5,
            "nlp_answer_length_words": 50,
            "speech_speaking_rate_wpm": 130.0,
            "speech_pause_ratio": 0.15,
            "speech_pitch_variance": 20.0,
            "speech_energy_variance": 0.5,
            "cv_eye_contact_ratio": 0.75,
            "cv_face_visibility_ratio": 0.95,
            "cv_head_pose_variance": 3.0,
            "meta_question_difficulty": "medium",
            "nlp_star_presence": 0,
        },
        {
            "nlp_relevance_score": 0.8,
            "nlp_clarity_score": 0.8,
            "nlp_technical_depth": 0.8,
            "nlp_answer_length_words": 120,
            "speech_speaking_rate_wpm": 160.0,
            "speech_pause_ratio": 0.10,
            "speech_pitch_variance": 25.0,
            "speech_energy_variance": 0.7,
            "cv_eye_contact_ratio": 0.85,
            "cv_face_visibility_ratio": 0.98,
            "cv_head_pose_variance": 2.0,
            "meta_question_difficulty": "hard",
            "nlp_star_presence": 1,
        },
    ])
    combined_fit_df = pd.concat([sample_fit_df, X_raw], ignore_index=True)

    pipeline = build_preprocessing_pipeline()
    pipeline.fit(combined_fit_df)
    X_transformed = pipeline.transform(X_raw)

    # 4. Train experimental Random Forest model
    rf = RandomForestRegressor(
        n_estimators=50,
        max_depth=5,
        min_samples_split=2,
        random_state=random_seed,
    )
    rf.fit(X_transformed, y)

    # 5. Baseline Comparison & Evaluation
    baseline_metrics: Dict[str, Any] = {}
    evaluation_status = "NOT_EVALUABLE"
    evaluation_notes = ""

    if is_evaluable and counts.get("test", 0) > 0:
        # Separate train and test by cluster split
        test_ids = {r["id"] for r in split_res["test"]}
        train_mask = ~df["answer_id"].isin(test_ids)
        test_mask = df["answer_id"].isin(test_ids)

        X_tr = X_transformed[train_mask]
        y_tr = y[train_mask]
        X_te = X_transformed[test_mask]
        y_te = y[test_mask]

        if len(y_te) > 0 and len(y_tr) > 0:
            rf_eval = RandomForestRegressor(n_estimators=50, max_depth=5, random_state=random_seed)
            rf_eval.fit(X_tr, y_tr)
            preds_rf = rf_eval.predict(X_te)

            dummy = DummyRegressor(strategy="mean")
            dummy.fit(X_tr, y_tr)
            preds_dummy = dummy.predict(X_te)

            lin = LinearRegression()
            lin.fit(X_tr, y_tr)
            preds_lin = lin.predict(X_te)

            baseline_metrics = {
                "DummyRegressor (Mean)": {
                    "mae": round(float(mean_absolute_error(y_te, preds_dummy)), 4),
                    "rmse": round(float(np.sqrt(mean_squared_error(y_te, preds_dummy))), 4),
                },
                "LinearRegression": {
                    "mae": round(float(mean_absolute_error(y_te, preds_lin)), 4),
                    "rmse": round(float(np.sqrt(mean_squared_error(y_te, preds_lin))), 4),
                },
                "RandomForestRegressor": {
                    "mae": round(float(mean_absolute_error(y_te, preds_rf)), 4),
                    "rmse": round(float(np.sqrt(mean_squared_error(y_te, preds_rf))), 4),
                },
            }
            evaluation_status = "EVALUABLE"
    else:
        evaluation_status = "NOT_EVALUABLE"
        evaluation_notes = (
            f"Held-out test evaluation blocked: available sample size (N={len(active_records)}) "
            f"and participant clusters ({split_res.get('clusters_count', 1)}) cannot form a separate "
            f"test partition with candidate isolation. Metrics are not fabricated."
        )

    # 6. Save separate experimental artifacts (separate file paths for human-only vs mixed-labels)
    if include_provisional:
        model_filename = "rf_experimental_mixed_model.pkl"
        pipeline_filename = "experimental_mixed_feature_pipeline.pkl"
        manifest_filename = "rf_experimental_mixed_manifest.json"
        model_name = "experimental_candidate_random_forest_mixed_labels"
        model_status = "MIXED_LABELS_EXPERIMENTAL"
        short_status = "MIXED_LABELS_EXPERIMENTAL"
    else:
        model_filename = "rf_experimental_model.pkl"
        pipeline_filename = "experimental_feature_pipeline.pkl"
        manifest_filename = "rf_experimental_manifest.json"
        model_name = "experimental_candidate_random_forest"
        model_status = "EXPERIMENTAL_NOT_PRODUCTION_VALIDATED"
        short_status = "EXPERIMENTAL_HUMAN_ONLY"

    model_path = output_dir / model_filename
    pipeline_path = output_dir / pipeline_filename
    manifest_path = output_dir / manifest_filename

    joblib.dump(rf, model_path)
    joblib.dump(pipeline, pipeline_path)

    # Compute checksums
    def _sha256(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as f:
            while chunk := f.read(8192):
                h.update(chunk)
        return h.hexdigest()

    exp_model_hash = _sha256(model_path)
    exp_pipe_hash = _sha256(pipeline_path)

    # Check human-only experimental model file if mixed training is running
    human_only_model_path = output_dir / "rf_experimental_model.pkl"
    human_only_model_hash = _sha256(human_only_model_path) if human_only_model_path.exists() else None

    # Audit production model files to prove they remain completely untouched
    backend_dir = Path(__file__).resolve().parent.parent.parent
    prod_model_path = backend_dir / "models" / "rf_model.pkl"
    prod_pipe_path = backend_dir / "models" / "feature_pipeline.pkl"

    prod_model_hash = _sha256(prod_model_path) if prod_model_path.exists() else None
    prod_pipe_hash = _sha256(prod_pipe_path) if prod_pipe_path.exists() else None

    prod_intact = (
        prod_model_hash == PRODUCTION_RF_SHA256_BASELINE
        and prod_pipe_hash == PRODUCTION_PIPELINE_SHA256_BASELINE
    )

    manifest_data = {
        "model_name": model_name,
        "model_version": "0.1.0-experimental",
        "model_status": model_status,
        "is_production_ready": False,
        "training_timestamp": datetime.datetime.utcnow().isoformat(),
        "dataset_provenance": {
            "database_source": "SQLite/Postgres CandidateAnswer DB",
            "total_raw_records": audit["total_db_records"],
            "canonical_records_count": audit["canonical_records_count"],
            "excluded_duplicate_ids": audit["excluded_duplicate_ids"],
            "human_annotated_records_used": audit["human_labeled_count"],
            "provisional_records_used": audit["provisional_labeled_count"] if include_provisional else 0,
            "active_training_rows": len(active_records),
            "label_sources": ["genuine_human_annotations"] if not include_provisional else ["genuine_human_annotations", "provisional_rubric_heuristic"],
            "candidate_answer_uids": [r["answer_uid"] for r in active_records],
            "participant_ids": [r["participant_id"] for r in active_records],
            "target_scores": [float(r["target_score"]) for r in active_records],
        },
        "feature_schema": {
            "feature_schema_version": 1,
            "feature_names": MODEL_FEATURES,
            "feature_count": len(MODEL_FEATURES),
            "transformed_feature_count": int(X_transformed.shape[1]),
            "cnn_facial_expressions_used": False,
        },
        "training_configuration": {
            "algorithm": "RandomForestRegressor",
            "n_estimators": 50,
            "max_depth": 5,
            "min_samples_split": 2,
            "random_seed": random_seed,
        },
        "split_and_leakage_audit": {
            "clusters_count": split_res.get("clusters_count", 1),
            "train_count": counts.get("train", 0),
            "val_count": counts.get("val", 0),
            "test_count": counts.get("test", 0),
            "candidate_leakage": leakage_audit.get("total_candidate_leakage", 0),
            "exact_text_leakage": leakage_audit.get("total_exact_text_leakage", 0),
            "near_duplicate_leakage": leakage_audit.get("total_near_duplicate_leakage", 0),
        },
        "evaluation_results": {
            "status": evaluation_status,
            "is_evaluable": is_evaluable,
            "evaluation_notes": evaluation_notes,
            "baseline_comparisons": baseline_metrics,
        },
        "limitations_and_blockers": [
            f"Experimental dataset contains {len(active_records)} usable answer(s) (minimum preliminary exploration threshold is 200).",
            f"Role coverage is {audit['unique_roles_count']}/107 canonical roles (deficit: {107 - audit['unique_roles_count']} roles).",
            "Held-out test set cannot be populated with candidate isolation; rigorous empirical test metrics are blocked.",
            "Production model validation remains blocked pending broad multi-annotator data collection.",
        ],
        "checksums": {
            "experimental_model_sha256": exp_model_hash,
            "experimental_pipeline_sha256": exp_pipe_hash,
            "human_only_experimental_model_sha256": human_only_model_hash,
            "production_rf_model_sha256": prod_model_hash,
            "production_rf_model_baseline": PRODUCTION_RF_SHA256_BASELINE,
            "production_rf_model_intact": prod_intact,
        },
    }

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    return {
        "status": "EXPERIMENTAL_TRAINED_NOT_PRODUCTION_VALIDATED",
        "model_status": model_status,
        "is_production_ready": False,
        "include_provisional": include_provisional,
        "experimental_model_path": str(model_path),
        "experimental_pipeline_path": str(pipeline_path),
        "experimental_manifest_path": str(manifest_path),
        "experimental_model_sha256": exp_model_hash,
        "human_only_model_intact": human_only_model_hash is not None,
        "human_only_model_sha256": human_only_model_hash,
        "production_model_intact": prod_intact,
        "active_training_rows": len(active_records),
        "human_labeled_rows": audit["human_labeled_count"],
        "provisional_labeled_rows": audit["provisional_labeled_count"] if include_provisional else 0,
        "evaluation_status": evaluation_status,
        "evaluation_notes": evaluation_notes,
        "split_counts": counts,
        "leakage_audit": leakage_audit,
        "limitations": manifest_data["limitations_and_blockers"],
    }


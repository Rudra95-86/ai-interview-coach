#!/usr/bin/env python3
"""
Dataset Annotation & Quality Pipeline CLI

Provides command-line utilities for:
1. Validating dataset schema, score ranges, and rubric consistency.
2. Checking exact and near duplicate candidate answers.
3. Computing role-aware coverage across 107 canonical roles and 3 experience levels.
4. Auditing inter-annotator agreement (MAE, Pearson r, disagreement count).
5. Performing participant-isolated, leakage-free dataset splitting.
6. Evaluating training readiness for future Random Forest retraining.
7. Exporting versioned dataset bundles with SHA-256 provenance manifests.

Usage:
    python backend/scripts/dataset_annotation_pipeline.py --action readiness
    python backend/scripts/dataset_annotation_pipeline.py --action coverage
    python backend/scripts/dataset_annotation_pipeline.py --action export --version v1.0
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root and backend dir are in python path
SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db.database import SessionLocal
from app.models.dataset_models import (
    Participant,
    CandidateAnswer,
    AnswerAnnotation,
    AnnotationAuditLog,
)
from app.services.dataset_annotation_service import (
    RUBRIC_WEIGHTS,
    calculate_rubric_overall_score,
    detect_duplicates,
    deduplicate_dataset_records,
    resolve_authoritative_target_score,
    validate_dataset_records,
    compute_inter_annotator_agreement,
    compute_role_coverage,
    leakage_free_dataset_split,
    check_training_readiness,
    export_annotated_dataset_bundle,
)


def load_records_from_db(db) -> List[Dict[str, Any]]:
    """Loads all CandidateAnswer records and attached annotations from the database."""
    answers = db.query(CandidateAnswer).all()
    records = []
    for a in answers:
        anns = db.query(AnswerAnnotation).filter(AnswerAnnotation.answer_id == a.id).all()
        submitted = [ann for ann in anns if ann.status in {"submitted", "adjudicated"}]
        score_info = resolve_authoritative_target_score(anns)
        rel = score_info["relevance_score"]
        sub = score_info["substance_score"]
        supp = score_info["supporting_detail_score"]
        clar = score_info["clarity_score"]
        ovr = score_info["overall_score"]

        ann_dicts = [
            {
                "id": ann.id,
                "annotation_uid": ann.annotation_uid,
                "annotator_id": ann.annotator_id,
                "relevance_score": ann.relevance_score,
                "substance_score": ann.substance_score,
                "supporting_detail_score": ann.supporting_detail_score,
                "clarity_score": ann.clarity_score,
                "overall_score": ann.overall_score,
                "status": ann.status,
                "is_adjudicated": ann.is_adjudicated,
            }
            for ann in submitted
        ]

        records.append({
            "id": a.id,
            "answer_id": a.answer_uid,
            "participant_id": a.participant_id,
            "question_id": a.question_id,
            "question_text": a.question_text,
            "target_role": a.target_role,
            "experience_level": a.experience_level,
            "interview_category": a.interview_category,
            "difficulty": a.difficulty,
            "transcript": a.transcript,
            "duration_seconds": a.duration_seconds,
            "relevance_score": rel,
            "substance_score": sub,
            "supporting_detail_score": supp,
            "clarity_score": clar,
            "overall_score": ovr,
            "status": a.status,
            "annotations": ann_dicts,
            "source": a.source,
            "created_at": a.created_at.isoformat() if a.created_at else None,
        })
    return records


def load_records_from_file(file_path: Path) -> List[Dict[str, Any]]:
    """Loads records from a JSON or JSONL file."""
    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")
    records = []
    if file_path.suffix.lower() == ".jsonl":
        with file_path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    else:
        with file_path.open(encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                records = data
            elif isinstance(data, dict) and "records" in data:
                records = data["records"]
            else:
                records = [data]
    return records


def run_validate(records: List[Dict[str, Any]]) -> None:
    print("\n" + "=" * 60)
    print(" 1. DATASET VALIDATION REPORT")
    print("=" * 60)
    res = validate_dataset_records(records)
    print(f"Total Records Tested : {res['total_records']}")
    print(f"Valid Records        : {res['valid_count']}")
    print(f"Invalid Records      : {res['invalid_count']}")
    print(f"Status               : {'PASS' if res['is_valid'] else 'FAIL'}")
    if res["errors"]:
        print(f"\nErrors (Showing first {min(10, len(res['errors']))}):")
        for err in res["errors"][:10]:
            print(f"  - {err}")


def run_duplicates(records: List[Dict[str, Any]], threshold: float = 0.85) -> None:
    print("\n" + "=" * 60)
    print(" 2. DUPLICATE & INTEGRITY DETECTION")
    print("=" * 60)
    res = detect_duplicates(records, near_dup_threshold=threshold)
    dedup_res = deduplicate_dataset_records(records)
    print(f"Total Collected Records: {dedup_res['total_records_count']}")
    print(f"Unique Canonical Records: {dedup_res['unique_records_count']}")
    print(f"Excluded Duplicates    : {dedup_res['exact_duplicates_count']}")
    print(f"Exact Duplicate Groups : {len(res['exact_duplicate_groups'])}")
    print(f"Near Duplicate Pairs   : {res['near_duplicate_count']} (threshold >= {threshold})")

    if dedup_res["duplicate_groups"]:
        print("\nDuplicate Group Breakdown & Canonical Selection:")
        for group in dedup_res["duplicate_groups"]:
            print(f"  - Canonical Retained : ID {group['canonical_id']} (Status: {group['canonical_status']}, Annotations: {group['canonical_annotation_count']})")
            print(f"    Excluded Duplicates: IDs {group['duplicate_ids']}")
            print(f"    Reason             : {group['selection_reason']}")

    if res["near_duplicate_pairs"]:
        print("\nNear Duplicate Samples:")
        for pair in res["near_duplicate_pairs"][:5]:
            print(f"  - Pair {pair['id_a']} <-> {pair['id_b']} (Similarity: {pair['similarity']})")


def run_coverage(records: List[Dict[str, Any]]) -> None:
    print("\n" + "=" * 60)
    print(" 3. ROLE & EXPERIENCE COVERAGE AUDIT")
    print("=" * 60)
    res = compute_role_coverage(records)
    print(f"Canonical Roles Supported : {res['total_canonical_roles']}")
    print(f"Roles Represented         : {res['covered_roles_count']} ({res['coverage_percentage']}%)")
    print(f"Underrepresented Roles (<5): {res['underrepresented_roles_count']}")
    print(f"\nExperience Distribution   : {res['experience_level_distribution']}")
    print(f"Category Distribution     : {res['interview_category_distribution']}")
    print(f"Quality Distribution      : {res['quality_range_distribution']}")
    print("\nTop Represented Roles:")
    for role, count in res["top_covered_roles"]:
        print(f"  - {role:<35}: {count} answers")


def run_agreement(records: List[Dict[str, Any]]) -> None:
    print("\n" + "=" * 60)
    print(" 4. INTER-ANNOTATOR AGREEMENT AUDIT")
    print("=" * 60)
    anns_by_ans: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        aid = r.get("answer_id") or r.get("id")
        if r.get("annotations"):
            anns_by_ans[aid].extend(r["annotations"])
        elif r.get("overall_score") is not None:
            anns_by_ans[aid].append(r)

    res = compute_inter_annotator_agreement(anns_by_ans)
    if res.get("status") == "insufficient_data":
        print(f"Status  : INSUFFICIENT DATA")
        print(f"Message : {res.get('message')}")
        return

    print(f"Dual-Annotated Answers : {res['dual_rated_count']}")
    print(f"Overall MAE            : {res['overall_mae']}")
    print(f"Pearson r              : {res['pearson_r']}")
    print("\nDimension MAE Breakdown:")
    for dim, mae in res["dimension_mae"].items():
        weight = RUBRIC_WEIGHTS.get(dim, 0.0)
        print(f"  - {dim:<18} (weight {int(weight*100)}%): MAE = {mae}")
    print(f"\nAgreement Distribution : {res['agreement_distribution']}")
    print(f"Pending Adjudications  : {res['disagreements_requiring_adjudication_count']}")


def run_split(records: List[Dict[str, Any]]) -> None:
    print("\n" + "=" * 60)
    print(" 5. LEAKAGE-FREE SPLITTING AUDIT")
    print("=" * 60)
    # Deduplicate before splitting so the audit evaluates canonical candidate records
    dedup = deduplicate_dataset_records(records)
    canonical_records = dedup["canonical_records"]
    dup_count = len(dedup["duplicate_records"])
    print(f"Total Raw Ingested Records : {len(records)}")
    print(f"Canonical Records Evaluated: {len(canonical_records)} ({dup_count} duplicate(s) excluded)")

    res = leakage_free_dataset_split(canonical_records)
    counts = res.get("counts", {})
    audit = res.get("leakage_audit", {})
    cluster_sizes = res.get("cluster_sizes", [])
    clusters_count = res.get("clusters_count", 0)
    print(f"Independent Split Clusters : {clusters_count} (Sizes: {cluster_sizes})")
    print(f"Train Records              : {counts.get('train', 0)}")
    print(f"Validation Records         : {counts.get('val', 0)}")
    print(f"Test Records               : {counts.get('test', 0)}")
    print(f"Candidate Leakage          : {audit.get('total_candidate_leakage', 0)} (Should be strictly 0)")
    print(f"Exact Text Leakage         : {audit.get('total_exact_text_leakage', 0)} (Should be strictly 0)")
    print(f"Near-Duplicate Leakage     : {audit.get('total_near_duplicate_leakage', 0)} (Should be strictly 0)")
    print(f"Question Overlap (T/T)     : {audit.get('question_overlap_train_test', 0)}")
    print(f"Evaluation Feasibility     : {res.get('evaluation_status', 'NOT_EVALUABLE')}")
    if not res.get("is_evaluable", False):
        print(f"  [!] {res.get('evaluation_reason', 'Cannot perform model evaluation: test partition is empty or clusters < 3.')}")


def run_readiness(records: List[Dict[str, Any]]) -> None:
    print("\n" + "=" * 60)
    print(" 6. RANDOM FOREST RETRAINING READINESS REPORT")
    print("=" * 60)
    res = check_training_readiness(records)
    print(f"Readiness Decision   : {res['status']}")
    print(f"Production Approved  : {res['is_ready_for_production_training']}")
    print(f"Total Collected      : {res.get('total_collected_answers', len(records))}")
    print(f"Excluded Duplicates  : {res.get('duplicate_answers_count', 0)}")
    print(f"Unique Usable Labels : {res['usable_labelled_answers']} / {res.get('unique_candidate_answers', len(records))}")
    print(f"Preliminary Deficit  : {res.get('preliminary_sample_deficit', 0)} answers (threshold: {res.get('preliminary_threshold', 200)})")
    print(f"Robust Benchmark Def : {res.get('robust_sample_deficit', 0)} answers (threshold: {res.get('robust_threshold', 1000)})")
    print(f"Role Coverage        : {res['unique_roles_count']}/{res['total_canonical_roles']} ({res['role_coverage_percentage']}%)")
    print(f"Target Role Dist (>=5): {res.get('roles_meeting_distribution_count', 0)}/{res.get('roles_meeting_distribution_target', 86)} roles (deficit: {res.get('roles_distribution_deficit', 86)})")
    if res.get("score_distribution"):
        dist = res["score_distribution"]
        print(f"Score Distribution   : Mean={dist.get('mean')}, Std={dist.get('std')}, Min={dist.get('min')}, Median={dist.get('median')}, Max={dist.get('max')}")

    print("\nIdentified Blockers & Limitations:")
    if res["limitations"]:
        for lim in res["limitations"]:
            print(f"  [!] {lim}")
    else:
        print("  None. All criteria met.")

    print("\nActionable Recommendations:")
    for rec in res["recommendations"]:
        print(f"  -> {rec}")


def run_export(db, output_dir: Path, version: str) -> None:
    print("\n" + "=" * 60)
    print(f" 7. EXPORTING ANNOTATED DATASET BUNDLE ({version})")
    print("=" * 60)
    res = export_annotated_dataset_bundle(db=db, output_dir=output_dir, version=version)
    print(f"Records Exported : {res['records_exported']}")
    print(f"JSONL Bundle     : {res['jsonl_path']}")
    print(f"Manifest Path    : {res['manifest_path']}")
    print(f"SHA-256 Checksum : {res['sha256']}")
    print(f"Splits Generated : {res['split_counts']}")
    print(f"Evaluation Status: {res.get('evaluation_status', 'NOT_EVALUABLE')}")


def run_train_experimental(db, output_dir: Path, include_provisional: bool = False) -> None:
    mode_str = "MIXED LABELS (Human + Provisional)" if include_provisional else "GENUINE HUMAN LABELS ONLY"
    print("\n" + "=" * 60)
    print(f" 8. EXPERIMENTAL RANDOM FOREST TRAINING ({mode_str})")
    print("=" * 60)
    from app.services.experimental_training_service import train_experimental_random_forest
    res = train_experimental_random_forest(db=db, output_dir=output_dir, include_provisional=include_provisional)
    print(f"Experimental Model Status: {res['model_status']}")
    print(f"Production Ready         : {res['is_production_ready']} (Strictly False)")
    print(f"Human-Labelled Examples  : {res['human_labeled_rows']}")
    print(f"Provisional Examples     : {res['provisional_labeled_rows']}")
    print(f"Total Active Training    : {res['active_training_rows']}")
    print(f"Evaluation Status        : {res['evaluation_status']}")
    if res.get("evaluation_notes"):
        print(f"  [!] {res['evaluation_notes']}")
    print(f"Experimental Model Path  : {res['experimental_model_path']}")
    print(f"Experimental Manifest    : {res['experimental_manifest_path']}")
    print(f"Experimental Model SHA256: {res['experimental_model_sha256']}")
    print(f"Production Model Intact  : {res['production_model_intact']} (Hash matched baseline)")
    if res.get("human_only_model_intact"):
        print(f"Human-Only Model Intact  : True (SHA256: {res['human_only_model_sha256']})")


def main():
    parser = argparse.ArgumentParser(description="Candidate Interview Dataset & Quality Pipeline CLI")
    parser.add_argument(
        "--action",
        choices=["validate", "duplicate-check", "coverage", "agreement", "split", "readiness", "export", "train-experimental", "all"],
        default="readiness",
        help="Action to execute",
    )
    parser.add_argument(
        "--include-provisional",
        action="store_true",
        default=False,
        help="Include provisional rubric-generated labels alongside human labels for experimental exploration.",
    )
    parser.add_argument(
        "--input-file",
        type=str,
        default=None,
        help="Path to candidate answer JSON/JSONL file. Defaults to loading from active SQLite database.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(BACKEND_DIR / "data" / "annotations"),
        help="Output directory for exports and manifests.",
    )
    parser.add_argument(
        "--version",
        type=str,
        default="v1.0",
        help="Dataset version identifier.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.85,
        help="Jaccard similarity threshold for near duplicate detection.",
    )

    args = parser.parse_args()

    db = SessionLocal()
    try:
        if args.input_file:
            input_path = Path(args.input_file)
            print(f"[*] Loading records from file: {input_path}")
            records = load_records_from_file(input_path)
        else:
            print("[*] Connecting to SQLite database and loading CandidateAnswer records...")
            records = load_records_from_db(db)

        print(f"[*] Loaded {len(records)} candidate answer records.")

        if args.action == "validate" or args.action == "all":
            run_validate(records)
        if args.action == "duplicate-check" or args.action == "all":
            run_duplicates(records, threshold=args.threshold)
        if args.action == "coverage" or args.action == "all":
            run_coverage(records)
        if args.action == "agreement" or args.action == "all":
            run_agreement(records)
        if args.action == "split" or args.action == "all":
            run_split(records)
        if args.action == "readiness" or args.action == "all":
            run_readiness(records)
        if args.action == "export" or args.action == "all":
            run_export(db, Path(args.output_dir), args.version)
        if args.action == "train-experimental" or args.action == "all":
            exp_dir = BACKEND_DIR / "models" / "experimental"
            run_train_experimental(db, exp_dir, include_provisional=args.include_provisional)

    finally:
        db.close()


if __name__ == "__main__":
    main()


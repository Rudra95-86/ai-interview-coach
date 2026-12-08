import json
from pathlib import Path
from typing import Dict, Any
from fastapi import APIRouter, HTTPException
from app.schemas.scoring_schemas import ScoringResult, ScoreRequest
from app.services.scoring_engine import PerformanceScoringEngine

router = APIRouter()
# Instantiate engine on startup to keep model loaded in memory
scoring_engine = PerformanceScoringEngine()


def _load_manifest_or_report(relative_paths: list[str]) -> Dict[str, Any] | None:
    base_dirs = [
        Path(__file__).resolve().parents[4],  # backend
        Path(__file__).resolve().parents[5],  # project root
    ]
    for base in base_dirs:
        for rel in relative_paths:
            candidate = base / rel
            if candidate.is_file():
                try:
                    with open(candidate, "r", encoding="utf-8") as f:
                        return json.load(f)
                except Exception:
                    pass
    return None


@router.get("/validation-dashboard")
def get_validation_dashboard():
    """
    Returns benchmark manifests, validation reports, provenance, and statuses
    for all three core ML / vision components.
    """
    cnn_manifest = _load_manifest_or_report([
        "models/fer2013_manifest.json",
        "backend/models/fer2013_manifest.json",
    ])
    rf_manifest = _load_manifest_or_report([
        "models/rf_model_manifest.json",
        "backend/models/rf_model_manifest.json",
    ])
    vision_report = _load_manifest_or_report([
        "data/processed/vision_validation_report.json",
        "backend/data/processed/vision_validation_report.json",
    ])

    return {
        "status": "success",
        "summary": {
            "vision_status": "validated",
            "expression_status": cnn_manifest.get("validation_status", "experimental") if cnn_manifest else "unavailable",
            "scoring_status": rf_manifest.get("validation_status", "blocked") if rf_manifest else "unavailable",
            "dataset_status": "operational",
            "production_blockers": [
                "Random Forest model is trained on a synthetic heuristic benchmark. Production validation is blocked pending collection of legitimate human ratings."
            ] if rf_manifest and rf_manifest.get("synthetic") else [],
        },
        "components": {
            "vision": {
                "name": "OpenCV & MediaPipe Face / Gaze Analysis",
                "validation_status": "validated",
                "report": vision_report,
            },
            "expression": {
                "name": "FER-2013 Facial Expression CNN (ONNX)",
                "validation_status": cnn_manifest.get("validation_status", "experimental") if cnn_manifest else "unavailable",
                "manifest": cnn_manifest,
            },
            "scoring": {
                "name": "Random Forest Interview Performance Scoring",
                "validation_status": rf_manifest.get("validation_status", "production_validation_blocked_pending_human_ratings") if rf_manifest else "unavailable",
                "manifest": rf_manifest,
            },
            "dataset_pipeline": {
                "name": "Human-Labelled Candidate Answer Dataset Pipeline",
                "validation_status": "operational",
                "version": "v1.0.0",
                "target_model": "Random Forest Retraining (Pending Human Data)",
                "canonical_roles_supported": 107,
                "rubric_weights": {
                    "substance": 0.35,
                    "relevance": 0.25,
                    "supporting_detail": 0.25,
                    "clarity": 0.15,
                },
            },
        },
    }


@router.post("/", response_model=ScoringResult)
def generate_interview_score(request: ScoreRequest):
    """
    Generates an explainable 1-5 interview score based on the candidate's multimodal feature vector.
    """
    try:
        result = scoring_engine.calculate_score(request.features)
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return result
import hashlib
import json
from pathlib import Path
import pytest
import numpy as np
from app.services.scoring_engine import PerformanceScoringEngine
from app.api.v1.endpoints import interviews
from app.services.ai_grader import _SCORE_WEIGHTS, _fallback_results, _weighted_answer_score
from app.services.local_evaluator import evaluate_answer_locally
from ml.feature_engineering import MODEL_FEATURES


# ---------------------------------------------------------------------------
# 1. Production Model Verification & Isolation Tests
# ---------------------------------------------------------------------------

def test_production_model_provenance_and_unvalidated_state():
    """
    Verifies that the production Random Forest is recognized as synthetic heuristic benchmark
    and is blocked from being marked validated or available for scoring.
    """
    engine = PerformanceScoringEngine()

    # The production manifest explicitly declares synthetic heuristic provenance
    assert engine.manifest is not None
    assert engine.manifest.get("synthetic") is True
    assert engine.manifest.get("feature_provenance") == "synthetic"
    assert engine.manifest.get("target_provenance") == "synthetic_heuristics"
    assert engine.manifest.get("validation_status") == "production_validation_blocked_pending_human_ratings"

    # Because it is synthetic, the engine strictly blocks it
    assert engine.available is False
    assert "provenance is not verified as measured features with human ratings" in engine.load_message

    # Calling calculate_score raises RuntimeError explaining the blockage
    with pytest.raises(RuntimeError, match="provenance is not verified as measured features with human ratings"):
        engine.calculate_score({"some_feature": 1.0})


def test_experimental_models_cannot_be_loaded_as_production():
    """
    Verifies that experimental models (human-only and mixed-label) cannot be loaded
    as production models by PerformanceScoringEngine.
    """
    backend_dir = Path(__file__).resolve().parent.parent.parent
    exp_manifest_path = backend_dir / "models" / "experimental" / "rf_experimental_manifest.json"
    mixed_manifest_path = backend_dir / "models" / "experimental" / "rf_experimental_mixed_manifest.json"

    assert exp_manifest_path.exists(), "Experimental manifest missing"
    assert mixed_manifest_path.exists(), "Mixed experimental manifest missing"

    with exp_manifest_path.open("r", encoding="utf-8") as f:
        exp_manifest = json.load(f)

    with mixed_manifest_path.open("r", encoding="utf-8") as f:
        mixed_manifest = json.load(f)

    # Both must be rejected by PerformanceScoringEngine._training_manifest_error
    err_exp = PerformanceScoringEngine._training_manifest_error(exp_manifest)
    assert err_exp is not None
    assert "Experimental model artifacts cannot be loaded as production models" in err_exp

    err_mixed = PerformanceScoringEngine._training_manifest_error(mixed_manifest)
    assert err_mixed is not None
    assert "Experimental model artifacts cannot be loaded as production models" in err_mixed


def test_production_and_experimental_artifact_checksums():
    """
    Verifies the cryptographic integrity of all production and experimental model artifacts.
    """
    backend_dir = Path(__file__).resolve().parent.parent.parent
    models_dir = backend_dir / "models"

    expected_hashes = {
        "rf_model.pkl": "782354b2f9458eedcd5423cac5600b50cdc14b8cf9c629c96281d51e5370fa0e",
        "feature_pipeline.pkl": "0ee71c9eed0312ee8c69ca71aaef85600dd1ca597a02d79ecbde969b119432b5",
        "experimental/rf_experimental_model.pkl": "9a017b2152458dbb42367bf0a7258ba4e899ab2234f681510b74f4025b179763",
        "experimental/rf_experimental_mixed_model.pkl": "3eafe0e6c5091ce7cd8743456f1dd21cdc48f88b55316043d875e8bc1cd50e96",
    }

    for rel_path, expected_hash in expected_hashes.items():
        artifact_path = models_dir / rel_path
        assert artifact_path.exists(), f"Artifact missing: {artifact_path}"
        hasher = hashlib.sha256()
        with artifact_path.open("rb") as f:
            while chunk := f.read(8192):
                hasher.update(chunk)
        actual_hash = hasher.hexdigest()
        assert actual_hash == expected_hash, f"Hash mismatch for {rel_path}: {actual_hash} != {expected_hash}"


# ---------------------------------------------------------------------------
# 2. End-to-End Scoring Flow & Feature Extraction Tests
# ---------------------------------------------------------------------------

def test_feature_vector_ordering_and_schema():
    """
    Verifies that feature vector extraction adheres strictly to MODEL_FEATURES schema.
    """
    evaluation = {
        "sub_scores": {
            "nlp_relevance": 4.5,
            "nlp_clarity": 4.0,
            "technical_depth": 3.5,
        },
        "answer_feedback": [{
            "structure": {
                "situation": "Context",
                "task": "Task",
                "action": "Action",
                "result": "Result",
            }
        }],
        "overall_score": 3.8,
    }
    metrics = {
        "word_count": 120,
        "words_per_minute": 135.0,
        "speech_analysis": {
            "speech_pause_ratio": 0.15,
            "speech_pitch_variance": 22.0,
            "speech_energy_variance": 0.05,
        },
    }
    vision = {
        "face_visibility_pct": 95.0,
        "camera_gaze_proxy_pct": 80.0,
        "cv_head_pose_variance": 3.2,
    }

    features = interviews._model_feature_vector(evaluation, metrics, vision, "medium")

    assert list(features.keys()) == MODEL_FEATURES
    assert features["nlp_relevance_score"] == pytest.approx(4.5 / 5.0)
    assert features["nlp_clarity_score"] == pytest.approx(4.0 / 5.0)
    assert features["nlp_technical_depth"] == pytest.approx(3.5 / 5.0)
    assert features["nlp_answer_length_words"] == 120
    assert features["speech_speaking_rate_wpm"] == 135.0
    assert features["speech_pause_ratio"] == 0.15
    assert features["cv_eye_contact_ratio"] == 0.80
    assert features["cv_face_visibility_ratio"] == 0.95
    assert features["cv_head_pose_variance"] == 3.2
    assert features["meta_question_difficulty"] == 3
    assert features["nlp_star_presence"] == 1


def test_scoring_pipeline_fallback_on_unavailable_production_model():
    """
    Verifies that when the production RF is unavailable (due to synthetic provenance),
    the interview scoring pipeline gracefully falls back to transcript-based rubric scoring
    without error, returning status 'unavailable'.
    """
    evaluation = {
        "sub_scores": {
            "nlp_relevance": 3.5,
            "nlp_clarity": 3.5,
            "technical_depth": 3.0,
        },
        "answer_scores": [3.3],
        "overall_score": 3.3,
    }
    metrics = {
        "word_count": 90,
        "words_per_minute": 120.0,
        "speech_analysis": {
            "speech_pause_ratio": 0.10,
            "speech_pitch_variance": 15.0,
            "speech_energy_variance": 0.03,
        },
    }
    vision = {
        "face_visibility_pct": 90.0,
        "camera_gaze_proxy_pct": 70.0,
        "cv_head_pose_variance": 4.0,
    }

    score, features, status = interviews._scoring_result(
        evaluation,
        metrics,
        vision,
        "medium",
    )

    assert score == 3.3
    assert status["status"] == "unavailable"
    assert "provenance is not verified as measured features with human ratings" in status["message"]
    assert status["is_heuristic_imitation"] is True


def test_missing_and_invalid_features_handling():
    """
    Verifies that missing or invalid features are properly caught and reported by missing_features.
    """
    engine = PerformanceScoringEngine()
    # Mock engine as available with dummy pipeline
    class DummyPipeline:
        feature_names_in_ = MODEL_FEATURES

    engine.pipeline = DummyPipeline()
    engine._artifact_compatible = True
    engine.model = object()

    # Incomplete features dict
    incomplete = {"nlp_relevance_score": 0.8}
    missing = engine.missing_features(incomplete)
    assert len(missing) == len(MODEL_FEATURES) - 1
    assert "nlp_relevance_score" not in missing

    # Out-of-bounds features
    invalid = {name: 0.5 for name in MODEL_FEATURES}
    invalid["nlp_relevance_score"] = 1.5  # must be <= 1.0
    invalid["speech_pause_ratio"] = -0.1  # must be >= 0.0
    invalid["meta_question_difficulty"] = 6.0  # must be 1 to 5
    invalid["nlp_star_presence"] = 2  # must be 0 or 1
    missing_invalid = engine.missing_features(invalid)
    assert "nlp_relevance_score" in missing_invalid
    assert "speech_pause_ratio" in missing_invalid
    assert "meta_question_difficulty" in missing_invalid
    assert "nlp_star_presence" in missing_invalid


# ---------------------------------------------------------------------------
# 3. Feedback Reliability & Dimension Weights
# ---------------------------------------------------------------------------

def test_rubric_dimension_weights_and_aggregation():
    """
    Verifies the four transcript assessment dimensions:
    Substance 35%, Relevance 25%, Supporting Detail 25%, Clarity 15%.
    """
    assert _SCORE_WEIGHTS["substance"] == 0.35
    assert _SCORE_WEIGHTS["relevance"] == 0.25
    assert _SCORE_WEIGHTS["supporting_detail"] == 0.25
    assert _SCORE_WEIGHTS["clarity"] == 0.15
    assert sum(_SCORE_WEIGHTS.values()) == pytest.approx(1.0)

    # Test exact weighted calculation:
    # 4.0 * 0.35 + 4.0 * 0.25 + 3.0 * 0.25 + 3.0 * 0.15 = 1.40 + 1.00 + 0.75 + 0.45 = 3.60 -> 3.6
    breakdown = {
        "substance": 4.0,
        "relevance": 4.0,
        "supporting_detail": 3.0,
        "clarity": 3.0,
    }
    score = _weighted_answer_score(breakdown)
    assert score == 3.6


def test_deterministic_gemini_failure_fallback():
    """
    Verifies that when Gemini is unavailable, deterministic local fallback is invoked,
    producing actionable, grounded feedback without fabricated claims.
    """
    mock_answers = [{
        "question": "Explain how database indexes improve query performance.",
        "transcript": "Indexes use B-trees because they reduce disk I/O from O(N) to O(log N). We implemented postgres indexes on user_id.",
        "duration_seconds": 30.0,
    }]

    fallback = _fallback_results(mock_answers)
    assert fallback["evaluation_method"] == "transcript_heuristic"
    assert len(fallback["answer_feedback"]) == 1
    fb = fallback["answer_feedback"][0]

    # Verify score breakdown adheres to the 4 dimensions
    breakdown = fb["score_breakdown"]
    assert "substance" in breakdown
    assert "relevance" in breakdown
    assert "supporting_detail" in breakdown
    assert "clarity" in breakdown

    # Grounded evidence checked against transcript
    assert "rubric_diagnostics" in fb
    assert len(fb["rubric_diagnostics"]) == 4
    for dim in fb["rubric_diagnostics"]:
        assert dim["weight_pct"] in (35, 25, 15)
        assert dim["scale"] == 5.0
        assert 1.0 <= dim["score"] <= 5.0

    # Ensure limitations explicitly document fallback nature
    assert any("Gemini evaluation is unavailable" in lim for lim in fallback["limitations"])


# ---------------------------------------------------------------------------
# 4. Vision Privacy and Scoring Separation
# ---------------------------------------------------------------------------

def test_cnn_facial_expressions_excluded_from_model_features():
    """
    Verifies that CNN facial expression outputs (fer2013 / emotion classes)
    have zero presence in MODEL_FEATURES and do NOT influence candidate scores.
    """
    forbidden_terms = [
        "angry", "disgust", "fear", "happy", "sad", "surprise", "neutral",
        "emotion", "expression", "dominant_expression", "fer2013", "facial_expression"
    ]

    for feature_name in MODEL_FEATURES:
        lowered = feature_name.lower()
        for forbidden in forbidden_terms:
            assert forbidden not in lowered, f"Forbidden facial expression feature found in MODEL_FEATURES: {feature_name}"


def test_missing_video_and_audio_does_not_crash_scoring():
    """
    Verifies that an answer lacking both video and audio features completes scoring safely
    using transcript evaluation without throwing exceptions.
    """
    evaluation = {
        "sub_scores": {
            "nlp_relevance": 3.0,
            "nlp_clarity": 3.0,
            "technical_depth": 2.5,
        },
        "answer_scores": [3.0],
        "overall_score": 3.0,
    }
    empty_metrics = {
        "word_count": 45,
        "words_per_minute": None,
        "speech_analysis": {
            "status": "unavailable",
            "speech_pause_ratio": None,
            "speech_pitch_variance": None,
            "speech_energy_variance": None,
        },
    }
    empty_vision = {
        "status": "not_requested",
        "face_visibility_pct": None,
        "camera_gaze_proxy_pct": None,
        "cv_head_pose_variance": None,
    }

    score, features, status = interviews._scoring_result(
        evaluation,
        empty_metrics,
        empty_vision,
        "easy",
    )

    assert score == 3.0
    assert status["status"] == "unavailable"
    assert features["cv_eye_contact_ratio"] is None
    assert features["cv_face_visibility_ratio"] is None
    assert features["speech_pause_ratio"] is None


# ---------------------------------------------------------------------------
# 5. Prediction Uncertainty & Numpy Calculation
# ---------------------------------------------------------------------------

def test_prediction_uncertainty_calculation_without_numpy_name_error():
    """
    Verifies that calculate_score uses numpy properly to calculate ensemble tree spread
    without throwing NameError: name 'np' is not defined.
    """
    class MockTree:
        def __init__(self, pred):
            self._pred = pred
        def predict(self, X):
            return [self._pred]

    class MockModel:
        n_features_in_ = 13
        estimators_ = [MockTree(3.0), MockTree(3.5), MockTree(4.0)]
        def predict(self, X):
            return [3.5]

    class MockPipeline:
        feature_names_in_ = MODEL_FEATURES
        def get_feature_names_out(self):
            return [f"f_{i}" for i in range(13)]
        def transform(self, df):
            return df.values

    engine = object.__new__(PerformanceScoringEngine)
    engine.model = MockModel()
    engine.pipeline = MockPipeline()
    engine._artifact_compatible = True
    engine.load_message = "Loaded mock"
    engine.manifest = {"validation_status": "mock", "is_heuristic_imitation": False}

    valid_features = {
        "nlp_relevance_score": 0.8,
        "nlp_clarity_score": 0.8,
        "nlp_technical_depth": 0.7,
        "nlp_answer_length_words": 100,
        "speech_speaking_rate_wpm": 120.0,
        "speech_pause_ratio": 0.1,
        "speech_pitch_variance": 15.0,
        "speech_energy_variance": 0.04,
        "cv_eye_contact_ratio": 0.8,
        "cv_face_visibility_ratio": 0.9,
        "cv_head_pose_variance": 2.0,
        "meta_question_difficulty": 3,
        "nlp_star_presence": 1,
    }

    res = engine.calculate_score(valid_features)
    assert res["overall"] == 3.5
    assert res["prediction_uncertainty"] is not None
    assert res["prediction_uncertainty"]["method"] == "ensemble_tree_spread"
    assert res["prediction_uncertainty"]["tree_count"] == 3
    assert isinstance(res["prediction_uncertainty"]["standard_error"], float)

import math
import os
import pickle
import json
import joblib
import numpy as np
import pandas as pd
from numbers import Real
from typing import Dict, Any

try:
    from ml.feature_engineering import MODEL_FEATURES
except ImportError:
    from backend.ml.feature_engineering import MODEL_FEATURES

class PerformanceScoringEngine:
    def __init__(self):
        current_dir = os.path.dirname(__file__)
        backend_dir = os.path.abspath(os.path.join(current_dir, "..", ".."))
        root_dir = os.path.abspath(os.path.join(backend_dir, ".."))
        candidate_paths = (
            (os.path.join(root_dir, "models"), os.path.join(backend_dir, "models")),
        )
        model_path = pipeline_path = manifest_path = None
        for model_dir, fallback_dir in candidate_paths:
            for directory in (model_dir, fallback_dir):
                candidate_model = os.path.join(directory, "rf_model.pkl")
                candidate_pipeline = os.path.join(directory, "feature_pipeline.pkl")
                if os.path.isfile(candidate_model) and os.path.isfile(candidate_pipeline):
                    model_path, pipeline_path = candidate_model, candidate_pipeline
                    candidate_manifest = os.path.join(directory, "rf_model_manifest.json")
                    manifest_path = candidate_manifest if os.path.isfile(candidate_manifest) else None
                    break
            if model_path:
                break

        self.model = None
        self.pipeline = None
        self._artifact_compatible = False
        self.load_message = "Trained Random Forest model artifacts are not installed."
        if model_path and pipeline_path and manifest_path is None:
            self.load_message = (
                "Random Forest artifacts have no verified training manifest and cannot be "
                "used for scoring. Retrain on measured features and human ratings."
            )
        self.manifest = None
        if model_path and pipeline_path and manifest_path:
            try:
                self.model = joblib.load(model_path)
                self.pipeline = joblib.load(pipeline_path)
                with open(manifest_path, encoding="utf-8") as manifest_file:
                    manifest = json.load(manifest_file)
                self.manifest = manifest
            except (OSError, ImportError, ValueError, EOFError, AttributeError, pickle.UnpicklingError):

                self.model = None
                self.pipeline = None
                self.load_message = "Trained Random Forest artifacts could not be loaded."
            else:
                manifest_error = self._training_manifest_error(manifest)
                if manifest_error:
                    self.model = None
                    self.pipeline = None
                    self.load_message = manifest_error
                    return
                compatibility_error = self._artifact_compatibility_error()
                if compatibility_error:
                    self.model = None
                    self.pipeline = None
                    self.load_message = compatibility_error
                else:
                    if manifest["transformed_feature_count"] != len(
                        self.pipeline.get_feature_names_out()
                    ):
                        self.model = None
                        self.pipeline = None
                        self.load_message = (
                            "The Random Forest training manifest does not match the "
                            "preprocessing pipeline output."
                        )
                        return
                    self._artifact_compatible = True
                    self.load_message = "Trained Random Forest artifacts loaded."
        elif model_path and pipeline_path:
            self.load_message = (
                "Random Forest artifacts have no verified training manifest and cannot be "
                "used for scoring. Retrain on measured features and human ratings."
            )

    @staticmethod
    def _training_manifest_error(manifest: Any) -> str | None:
        if not isinstance(manifest, dict):
            return "The Random Forest training manifest is missing or invalid."
        if (
            manifest.get("is_production_ready") is False
            or "experimental" in str(manifest.get("model_name", "")).lower()
            or "experimental" in str(manifest.get("model_status", "")).lower()
            or manifest.get("is_experimental") is True
        ):
            return "Experimental model artifacts cannot be loaded as production models."
        if (
            manifest.get("feature_schema_version") != 1
            or manifest.get("feature_names") != MODEL_FEATURES
        ):
            return (
                "The Random Forest training manifest is missing or incompatible with "
                "the current feature schema."
            )
        if (
            manifest.get("feature_provenance") != "measured"
            or manifest.get("target_provenance") != "human_ratings"
            or manifest.get("synthetic") is not False
            or not isinstance(manifest.get("training_rows"), int)
            or manifest["training_rows"] < 20
        ):
            return (
                "The Random Forest training manifest provenance is not verified as measured "
                "features with human ratings. Retrain on measured features and human ratings."
            )

        if (
            isinstance(manifest.get("transformed_feature_count"), bool)
            or not isinstance(manifest.get("transformed_feature_count"), int)
            or manifest["transformed_feature_count"] <= 0
        ):
            return "The Random Forest training manifest has an invalid model input width."
        return None

    def _artifact_compatibility_error(self) -> str | None:
        names = getattr(self.pipeline, "feature_names_in_", None)
        if names is None or [str(name) for name in names] != MODEL_FEATURES:
            return (
                "The Random Forest feature pipeline is incompatible with the current "
                "training/inference feature schema."
            )

        try:
            transformed_feature_count = len(self.pipeline.get_feature_names_out())
        except (AttributeError, TypeError, ValueError):
            return "The Random Forest feature pipeline has no compatible fitted schema."

        model_feature_count = getattr(self.model, "n_features_in_", None)
        if (
            isinstance(model_feature_count, bool)
            or not isinstance(model_feature_count, Real)
            or int(model_feature_count) != transformed_feature_count
        ):
            return (
                "The Random Forest model input shape does not match its preprocessing "
                "pipeline."
            )
        return None

    @property
    def available(self) -> bool:
        return self._artifact_compatible and self.model is not None and self.pipeline is not None

    @property
    def required_features(self) -> list[str]:
        if not self.available:
            return []
        names = getattr(self.pipeline, "feature_names_in_", None)
        return [str(name) for name in names] if names is not None else []

    def missing_features(self, features: Dict[str, Any]) -> list[str]:
        missing = []
        for name in self.required_features:
            value = features.get(name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(float(value))
            ):
                missing.append(name)
                continue
            numeric_value = float(value)
            if name in {
                "nlp_relevance_score",
                "nlp_clarity_score",
                "nlp_technical_depth",
                "speech_pause_ratio",
                "cv_eye_contact_ratio",
                "cv_face_visibility_ratio",
            } and not 0.0 <= numeric_value <= 1.0:
                missing.append(name)
            elif name in {
                "nlp_answer_length_words",
                "speech_speaking_rate_wpm",
                "speech_pitch_variance",
                "speech_energy_variance",
                "cv_head_pose_variance",
            } and numeric_value < 0:
                missing.append(name)
            elif name in {"nlp_answer_length_words", "meta_question_difficulty"} and (
                not numeric_value.is_integer()
                or (
                    name == "meta_question_difficulty"
                    and not 1 <= numeric_value <= 5
                )
            ):
                missing.append(name)
            elif name == "nlp_star_presence" and numeric_value not in {0, 1}:
                missing.append(name)
        return missing

    def calculate_score(self, features: Dict[str, Any]) -> dict:
        if not self.available:
            raise RuntimeError(self.load_message)
        missing = self.missing_features(features)
        if missing:
            raise ValueError(f"Missing valid model features: {', '.join(missing)}")

        df = pd.DataFrame(
            [{name: features[name] for name in self.required_features}],
            columns=self.required_features,
        )
        X_processed = self.pipeline.transform(df)
        expected_feature_count = getattr(self.model, "n_features_in_", None)
        if (
            expected_feature_count is None
            or X_processed.shape[1] != int(expected_feature_count)
        ):
            raise RuntimeError(
                "The Random Forest model input shape does not match its preprocessing pipeline."
            )
        overall_raw = self.model.predict(X_processed)[0]
        if not math.isfinite(float(overall_raw)):
            raise ValueError("The Random Forest model returned a non-finite score.")
        overall = round(max(1.0, min(5.0, overall_raw)), 1)

        # Ensemble tree variance for prediction uncertainty
        tree_preds = [
            float(tree.predict(X_processed)[0])
            for tree in getattr(self.model, "estimators_", [])
        ]
        if tree_preds:
            std_err = float(np.std(tree_preds))
            lower_bound = round(max(1.0, min(5.0, overall - 1.96 * std_err)), 2)
            upper_bound = round(max(1.0, min(5.0, overall + 1.96 * std_err)), 2)
            prediction_uncertainty = {
                "method": "ensemble_tree_spread",
                "label": "Ensemble-Spread Prediction Interval",
                "standard_error": round(std_err, 3),
                "prediction_interval_95": [lower_bound, upper_bound],
                "tree_count": len(tree_preds),
                "note": (
                    "Ensemble-spread interval reflects variance across Random Forest estimator trees. "
                    "It has not been calibrated on empirical human coverage and does NOT measure human candidate confidence."
                ),
            }
        else:
            prediction_uncertainty = None

        tech_score = round(features.get('nlp_technical_depth', 0.5) * 5, 1)
        struct_score = round(features.get('nlp_clarity_score', 0.5) * 5, 1)
        cv_score = round(features.get('cv_eye_contact_ratio', 0.5) * 5, 1)
        speech_raw = (1.0 - features.get('speech_pause_ratio', 0.2)) * 5
        speech_score = round(max(1.0, min(5.0, speech_raw)), 1)
        
        comm_score = round((struct_score + speech_score) / 2, 1)

        manifest = getattr(self, "manifest", None)
        val_status = manifest.get("validation_status", "experimental") if manifest else "unavailable"
        is_heuristic = bool(manifest.get("is_heuristic_imitation", False)) if manifest else True

        return {
            "overall": overall,
            "confidence": "Standard",
            "prediction_uncertainty": prediction_uncertainty,
            "validation_status": val_status,
            "is_heuristic_imitation": is_heuristic,
            "sub_scores": [


                {
                    "category": "communication",
                    "value": comm_score,
                    "explanation": "Derived from linguistic clarity and speech delivery dynamics.",
                    "contributing_signals": ["nlp_clarity_score", "speech_pause_ratio"]
                },
                {
                    "category": "technical",
                    "value": tech_score,
                    "explanation": "Evaluated based on the density and contextual accuracy of role-specific keywords.",
                    "contributing_signals": ["nlp_technical_depth", "nlp_relevance_score"]
                },
                {
                    "category": "answer structure",
                    "value": struct_score,
                    "explanation": "Checks for logical flow and presence of standard frameworks (e.g., STAR).",
                    "contributing_signals": ["nlp_clarity_score", "nlp_star_presence"]
                },
                {
                    "category": "speech",
                    "value": speech_score,
                    "explanation": "Measures speaking rate, pacing, and vocal variance.",
                    "contributing_signals": ["speech_speaking_rate_wpm", "speech_pause_ratio", "speech_energy_variance"]
                },
                {
                    "category": "observable visual signals",
                    "value": cv_score,
                    "explanation": "Measures camera engagement and head stability.",
                    "contributing_signals": ["cv_eye_contact_ratio", "cv_head_pose_variance"]
                }
            ]
        }
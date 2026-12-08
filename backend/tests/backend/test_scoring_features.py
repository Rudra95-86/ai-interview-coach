import wave

import numpy as np
import pandas as pd
import pytest

from app.api.v1.endpoints import interviews
from app.services.audio_features import analyze_audio_speech, calculate_speech_features
from app.services import scoring_engine as scoring_engine_module
from app.services.scoring_engine import PerformanceScoringEngine
from ml.feature_engineering import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    PASSTHROUGH_FEATURES,
    build_preprocessing_pipeline,
)


def _complete_inputs():
    evaluation = {
        "sub_scores": {
            "nlp_relevance": 4.0,
            "nlp_clarity": 3.5,
            "technical_depth": 4.5,
        },
        "answer_feedback": [{
            "structure": {
                "situation": "Context",
                "task": "Task",
                "action": "Action",
                "result": "Result",
            },
        }],
        "answer_scores": [2.0],
    }
    metrics = {
        "word_count": 80,
        "words_per_minute": 130.0,
        "speech_analysis": {
            "speech_pause_ratio": 0.12,
            "speech_pitch_variance": 18.0,
            "speech_energy_variance": 0.04,
        },
    }
    vision = {
        "face_visibility_pct": 92.0,
        "camera_gaze_proxy_pct": 75.0,
        "cv_head_pose_variance": 5.5,
    }
    return evaluation, metrics, vision


class _Scorer:
    available = True
    load_message = "model unavailable"

    def __init__(self):
        self.calls = 0

    @staticmethod
    def missing_features(features):
        return [
            name for name in MODEL_FEATURES
            if features.get(name) is None
        ]

    def calculate_score(self, features):
        assert self.missing_features(features) == []
        self.calls += 1
        return {"overall": 4.6}


def test_complete_measured_vector_uses_random_forest_result(monkeypatch):
    evaluation, metrics, vision = _complete_inputs()
    scorer = _Scorer()
    monkeypatch.setattr(interviews, "performance_scorer", scorer)

    score, features, status = interviews._scoring_result(
        evaluation,
        metrics,
        vision,
        "medium",
    )

    assert list(features) == MODEL_FEATURES
    assert scorer.calls == 1
    assert score == 4.6
    assert status["status"] == "random_forest"
    assert status["missing_features"] == []


@pytest.mark.parametrize(
    "feature",
    [
        "speech_pause_ratio",
        "speech_pitch_variance",
        "speech_energy_variance",
        "cv_eye_contact_ratio",
        "cv_face_visibility_ratio",
        "cv_head_pose_variance",
    ],
)
def test_each_unmeasured_modality_feature_falls_back_honestly(monkeypatch, feature):
    evaluation, metrics, vision = _complete_inputs()
    if feature.startswith("speech_"):
        metrics["speech_analysis"][feature] = None
    elif feature == "cv_eye_contact_ratio":
        vision["camera_gaze_proxy_pct"] = None
    elif feature == "cv_face_visibility_ratio":
        vision["face_visibility_pct"] = None
    else:
        vision[feature] = None
    scorer = _Scorer()
    monkeypatch.setattr(interviews, "performance_scorer", scorer)

    score, _, status = interviews._scoring_result(
        evaluation,
        metrics,
        vision,
        "medium",
    )

    assert score == 2.0
    assert scorer.calls == 0
    assert status["status"] == "insufficient_features"
    assert status["missing_features"] == [feature]
    assert feature in status["missing_feature_requirements"]


def test_model_and_training_feature_order_match():
    assert MODEL_FEATURES == (
        NUMERIC_FEATURES + CATEGORICAL_FEATURES + PASSTHROUGH_FEATURES
    )


def test_preprocessing_pipeline_uses_the_training_schema_for_inference():
    evaluation, metrics, vision = _complete_inputs()
    features = interviews._model_feature_vector(evaluation, metrics, vision, "medium")
    training_rows = [
        {**features, "meta_question_difficulty": difficulty}
        for difficulty in range(1, 6)
    ]
    pipeline = build_preprocessing_pipeline()
    pipeline.fit(pd.DataFrame(training_rows, columns=MODEL_FEATURES))
    inference_frame = pd.DataFrame(
        [{name: features[name] for name in MODEL_FEATURES}],
        columns=MODEL_FEATURES,
    )

    transformed = pipeline.transform(inference_frame)

    assert [str(name) for name in pipeline.feature_names_in_] == MODEL_FEATURES
    assert transformed.shape == (1, len(pipeline.get_feature_names_out()))
    assert np.isfinite(transformed).all()


def test_inference_orders_features_and_uses_model_prediction():
    evaluation, metrics, vision = _complete_inputs()
    features = interviews._model_feature_vector(
        evaluation,
        metrics,
        vision,
        "medium",
    )

    class Pipeline:
        feature_names_in_ = MODEL_FEATURES

        def __init__(self):
            self.columns = None

        def transform(self, frame):
            self.columns = list(frame.columns)
            return np.ones((1, 13))

    class Model:
        n_features_in_ = 13

        def predict(self, values):
            assert values.shape == (1, 13)
            return [4.2]

    engine = object.__new__(PerformanceScoringEngine)
    engine.model = Model()
    engine.pipeline = Pipeline()
    engine._artifact_compatible = True
    engine.load_message = "loaded"

    score = engine.calculate_score(dict(reversed(list(features.items()))))

    assert score["overall"] == 4.2
    assert engine.pipeline.columns == MODEL_FEATURES


def test_incompatible_artifact_schema_is_rejected():
    class Pipeline:
        feature_names_in_ = list(reversed(MODEL_FEATURES))

    engine = object.__new__(PerformanceScoringEngine)
    engine.pipeline = Pipeline()
    engine.model = object()

    assert "incompatible" in engine._artifact_compatibility_error()


def test_model_and_pipeline_width_mismatch_is_rejected():
    class Pipeline:
        feature_names_in_ = MODEL_FEATURES

        @staticmethod
        def get_feature_names_out():
            return [f"feature_{index}" for index in range(12)]

    class Model:
        n_features_in_ = 13

    engine = object.__new__(PerformanceScoringEngine)
    engine.pipeline = Pipeline()
    engine.model = Model()

    assert "input shape" in engine._artifact_compatibility_error()


def test_training_manifest_rejects_synthetic_feature_provenance():
    manifest = {
        "feature_schema_version": 1,
        "feature_names": MODEL_FEATURES,
        "feature_provenance": "measured",
        "target_provenance": "human_ratings",
        "synthetic": True,
        "training_rows": 80,
        "transformed_feature_count": 17,
    }

    assert "provenance" in PerformanceScoringEngine._training_manifest_error(manifest)


@pytest.mark.parametrize(
    ("feature", "value"),
    [
        ("speech_pause_ratio", 1.2),
        ("speech_pitch_variance", float("nan")),
        ("cv_face_visibility_ratio", True),
        ("meta_question_difficulty", 2.5),
        ("nlp_answer_length_words", 12.5),
    ],
)
def test_model_gate_rejects_invalid_feature_values(feature, value):
    class Pipeline:
        feature_names_in_ = MODEL_FEATURES

    engine = object.__new__(PerformanceScoringEngine)
    engine.model = object()
    engine.pipeline = Pipeline()
    engine._artifact_compatible = True
    engine.load_message = "loaded"
    evaluation, metrics, vision = _complete_inputs()
    features = interviews._model_feature_vector(evaluation, metrics, vision, "medium")
    features[feature] = value

    assert feature in engine.missing_features(features)


def test_unavailable_model_cannot_claim_a_score():
    engine = object.__new__(PerformanceScoringEngine)
    engine.model = None
    engine.pipeline = None
    engine._artifact_compatible = False
    engine.load_message = "Model artifacts are unavailable."

    with pytest.raises(RuntimeError, match="unavailable"):
        engine.calculate_score({})


def test_legacy_artifacts_without_training_provenance_are_rejected(monkeypatch):
    monkeypatch.setattr(
        scoring_engine_module.os.path,
        "isfile",
        lambda path: path.endswith(("rf_model.pkl", "feature_pipeline.pkl")),
    )

    engine = PerformanceScoringEngine()

    assert not engine.available
    assert "training manifest" in engine.load_message


def test_audio_features_are_measured_from_samples():
    sample_rate = 16_000
    first_tone = np.sin(
        2 * np.pi * 200 * np.arange(sample_rate) / sample_rate
    ).astype(np.float32) * 0.2
    silence = np.zeros(sample_rate, dtype=np.float32)
    second_tone = np.sin(
        2 * np.pi * 230 * np.arange(sample_rate) / sample_rate
    ).astype(np.float32) * 0.2

    features = calculate_speech_features(
        np.concatenate([first_tone, silence, second_tone]),
        sample_rate,
    )

    assert features["speech_pause_ratio"] >= 0.3
    assert features["speech_pitch_variance"] is not None
    assert features["speech_energy_variance"] > 0


def test_audio_feature_extraction_rejects_insufficient_samples():
    with pytest.raises(ValueError, match="too short"):
        calculate_speech_features(np.zeros(4), 16_000)


def test_audio_file_is_decoded_and_analyzed(tmp_path):
    sample_rate = 16_000
    voice = np.sin(
        2 * np.pi * 180 * np.arange(sample_rate * 2) / sample_rate
    ).astype(np.float32) * 0.2
    samples = np.concatenate([voice, np.zeros(sample_rate), voice])
    pcm_samples = np.asarray(samples * 32767, dtype=np.int16)
    audio_path = tmp_path / "answer.wav"
    with wave.open(str(audio_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_samples.tobytes())

    result = analyze_audio_speech(str(audio_path))

    assert result["status"] == "analyzed"
    assert result["speech_pause_ratio"] > 0
    assert result["speech_pitch_variance"] is not None
    assert result["speech_energy_variance"] > 0

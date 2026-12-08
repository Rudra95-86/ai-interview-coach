import os
from app.services.scoring_engine import PerformanceScoringEngine

def test_ml_artifacts_exist():
    """Ensures the trained model and feature pipeline files are present."""
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    model_path = os.path.join(base_dir, "models", "rf_model.pkl")
    pipeline_path = os.path.join(base_dir, "models", "feature_pipeline.pkl")
    
    assert os.path.exists(model_path), f"Random Forest model is missing at {model_path}!"
    assert os.path.exists(pipeline_path), f"Feature pipeline is missing at {pipeline_path}!"

def test_model_inference_boundaries():
    """Legacy artifacts without measured training provenance must not score."""
    scorer = PerformanceScoringEngine()

    assert not scorer.available
    assert "training manifest" in scorer.load_message
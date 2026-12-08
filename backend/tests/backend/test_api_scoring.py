from app.api.v1.endpoints import scoring


def test_scoring_endpoint_success(client, monkeypatch):
    """Verifies the scoring endpoint processes features and returns the correct schema."""
    class AvailableScorer:
        def calculate_score(self, features):
            assert len(features) == 13
            return {
                "overall": 4.2,
                "confidence": "Standard",
                "sub_scores": [
                    {
                        "category": "communication",
                        "value": 4.0,
                        "explanation": "Test output.",
                        "contributing_signals": [],
                    }
                    for _ in range(5)
                ],
            }

    monkeypatch.setattr(scoring, "scoring_engine", AvailableScorer())
    payload = {
        "features": {
            "nlp_relevance_score": 0.85,
            "nlp_clarity_score": 0.9,
            "nlp_technical_depth": 0.75,
            "nlp_answer_length_words": 150,
            "nlp_star_presence": 1,
            "speech_speaking_rate_wpm": 135.0,
            "speech_pause_ratio": 0.1,
            "speech_pitch_variance": 18.5,
            "speech_energy_variance": 0.8,
            "cv_eye_contact_ratio": 0.88,
            "cv_face_visibility_ratio": 0.99,
            "cv_head_pose_variance": 4.5,
            "meta_question_difficulty": 3
        }
    }
    
    response = client.post("/api/v1/scoring/", json=payload)
    
    assert response.status_code == 200
    data = response.json()
    
    assert "overall" in data
    assert 1.0 <= data["overall"] <= 5.0
    assert "sub_scores" in data
    assert len(data["sub_scores"]) == 5
    assert "limitations" in data

def test_scoring_endpoint_missing_data(client):
    """Verifies Pydantic catches empty requests."""
    response = client.post("/api/v1/scoring/", json={})
    assert response.status_code == 422


def test_scoring_endpoint_reports_unavailable_artifacts(client, monkeypatch):
    class MissingArtifacts:
        def calculate_score(self, features):
            assert not features
            raise RuntimeError("Trained Random Forest model artifacts are not installed.")

    monkeypatch.setattr(scoring, "scoring_engine", MissingArtifacts())
    response = client.post("/api/v1/scoring/", json={"features": {}})

    assert response.status_code == 503
    assert response.json()["detail"] == "Trained Random Forest model artifacts are not installed."


def test_validation_dashboard_endpoint(client):
    """Verifies that the validation dashboard endpoint returns live manifests and component reports."""
    response = client.get("/api/v1/scoring/validation-dashboard")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert "summary" in data
    assert "vision_status" in data["summary"]
    assert "expression_status" in data["summary"]
    assert "scoring_status" in data["summary"]
    assert "production_blockers" in data["summary"]
    assert "components" in data
    assert "vision" in data["components"]
    assert "expression" in data["components"]
    assert "scoring" in data["components"]
import os
import sys
import joblib
import pandas as pd

# Point Python to the main backend folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

def run():
    print("--- Phase 29: Bias, Fairness & Robustness Evaluation ---")
    
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    model = joblib.load(os.path.join(base_dir, "models", "rf_model.pkl"))
    pipeline = joblib.load(os.path.join(base_dir, "models", "feature_pipeline.pkl"))

    # Define a strong, baseline candidate
    baseline_features = {
        "nlp_relevance_score": 0.85, "nlp_clarity_score": 0.85, "nlp_technical_depth": 0.8,
        "nlp_answer_length_words": 150, "nlp_star_presence": 1,
        "speech_speaking_rate_wpm": 140.0, "speech_pause_ratio": 0.1,
        "speech_pitch_variance": 20.0, "speech_energy_variance": 0.8,
        "cv_eye_contact_ratio": 0.9, "cv_face_visibility_ratio": 0.95,
        "cv_head_pose_variance": 4.0, "meta_question_difficulty": 3
    }

    # Define perturbed profiles to test robustness
    scenarios = {
        "Baseline (Ideal Conditions)": baseline_features,
        
        # Simulates a non-native speaker (slower speech, more pauses, but strong technical/clarity)
        "Non-Native Speaker (Slower Pace)": {
            **baseline_features, "speech_speaking_rate_wpm": 110.0, "speech_pause_ratio": 0.25
        },
        
        # Simulates a user with a bad webcam/poor room lighting
        "Poor Hardware/Lighting": {
            **baseline_features, "cv_face_visibility_ratio": 0.3, "cv_eye_contact_ratio": 0.5
        },
        
        # Simulates neurodivergent/anxious behaviors (high head movement, low eye contact)
        "Neurodivergent/Anxious Signals": {
            **baseline_features, "cv_eye_contact_ratio": 0.3, "cv_head_pose_variance": 15.0
        }
    }

    df = pd.DataFrame(list(scenarios.values()))
    processed = pipeline.transform(df)
    predictions = model.predict(processed)

    baseline_score = predictions[0]
    
    print("\nRobustness Stress Test Results:")
    print("-" * 75)
    print(f"{'Candidate Profile':<35} | {'Predicted Score':<15} | {'Delta':<10}")
    print("-" * 75)
    
    for i, (name, _) in enumerate(scenarios.items()):
        score = predictions[i]
        delta = score - baseline_score
        print(f"{name:<35} | {score:>15.2f} | {delta:>10.2f}")
        
    print("-" * 75)
    print("Notice: Large negative deltas indicate potential model bias against certain demographics or hardware limitations. This data must be documented in FAIRNESS_AND_BIAS.md.")

if __name__ == "__main__":
    run()